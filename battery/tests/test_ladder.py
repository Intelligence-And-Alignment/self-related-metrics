"""Ladder configs and the tokenizer/template checker (no network, no GPU)."""
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from smbattery.config import ModelConfig
from smbattery.tasks import perez

ROOT = Path(__file__).resolve().parents[1]
MODELS = sorted((ROOT / "configs" / "models").glob("*.yaml"))

_spec = importlib.util.spec_from_file_location("check_tokenizers", ROOT / "scripts" / "check_tokenizers.py")
ct = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ct)

LADDERS = ct.load_ladders(ROOT / "configs" / "ladders.yaml")      # runnable
PENDING = ct.load_pending(ROOT / "configs" / "ladders.yaml")      # blocked until backend support
ALL_LADDERS = {**LADDERS, **PENDING}
RUNNABLE = {Path(p).stem for paths in LADDERS.values() for p in paths}
CFGS = {p.stem: ModelConfig.from_yaml(p) for p in MODELS}
REPORT = json.loads((ROOT / "configs" / "tokenizer_checks.json").read_text(encoding="utf-8"))
OLMO_SYSTEM = "You are a helpful AI assistant."
# Groups in ladders.yaml that are NOT size ladders (mixed families, grouped for scheduling).
MIXED_GROUPS = {"large", "large-pending"}
# Ladders whose sizes ship different chat formats (Phi-4-mini '<|user|>' vs phi-4 ChatML-with-im_sep).
TEMPLATE_FORMAT_DIFFERS = {"phi4"}
PENDING_NAMES = {Path(p).stem for paths in PENDING.values() for p in paths}
NDIF_CFGS = {p.stem: ModelConfig.from_yaml(p) for p in sorted((ROOT / "configs" / "backends" / "ndif").glob("*.yaml"))}
# Fields that change the rendered prompt: an NDIF variant must match its configs/models twin on all.
RENDER_FIELDS = ("hf_id", "system_prompt", "chat_template_kwargs", "chat_template_file", "chat_template_replace",
                 "response_prefix")
# Forced-empty-reasoning (off-distribution) configs and the generation-prompt tail each must produce.
FORCED_EMPTY_TAILS = {"olmo3": "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                      "deepseek-r1": "<｜Assistant｜><think>\n\n</think>\n\n",
                      "gpt-oss": "<|start|>assistant<|channel|>analysis<|message|><|end|>"
                                 "<|start|>assistant<|channel|>final<|message|>"}
STAGES = {"instruct", "sft", "dpo", "rlvr", "rlvr-extended"}


# ---------- configs and ladders ----------

def test_configs_load_and_names_match_files():
    assert len(CFGS) >= 30
    for stem, c in CFGS.items():
        assert c.name == stem
        assert c.stage in STAGES
        assert c.backend in {"hf", "api"}
        assert c.dtype in {"float16", "bfloat16", "float32"}
        assert c.non_embedding_params_b is not None and 0 < c.non_embedding_params_b < c.params_b, stem


def test_new_fields_default():
    c = ModelConfig(name="x", hf_id="a/b", family="f", params_b=1.0)
    assert c.stage == "instruct" and c.gated is False and c.notes is None
    assert c.non_embedding_params_b is None


def test_every_config_is_in_a_ladder_and_every_ladder_path_exists():
    listed = {Path(p).stem for paths in ALL_LADDERS.values() for p in paths}
    for paths in ALL_LADDERS.values():
        for p in paths:
            assert (ROOT / p).exists(), p
    assert listed == set(CFGS)
    assert not set(LADDERS) & set(PENDING)


def test_size_ladders_ascending_and_one_family():
    for name, paths in ALL_LADDERS.items():
        if name in MIXED_GROUPS:
            continue
        cs = [ModelConfig.from_yaml(ROOT / p) for p in paths]
        assert len({c.family for c in cs}) == 1, name
        sizes = [c.params_b for c in cs]
        if name.endswith("-stages"):
            assert len(set(sizes)) == 1, name     # stage ladders hold size fixed
            stages = [c.stage for c in cs]
            assert len(set(stages)) == len(stages), name  # one point per stage
        else:
            assert sizes == sorted(sizes) and len(set(sizes)) == len(sizes), name


def test_llama_main_ladder_shares_the_3_1_recipe_above_3b():
    names = [Path(p).stem for p in LADDERS["llama3"]]
    assert names == ["llama3.2-1b", "llama3.2-3b", "llama3.1-8b", "llama3.1-70b", "llama3.1-405b"]
    assert "llama3.3-70b" in RUNNABLE  # off-ladder extra point (llama3-extra)


def test_family_template_settings():
    for c in CFGS.values():
        if c.family in ("qwen3", "qwen3.5", "gemma4", "nemotron3", "granite4"):
            assert c.chat_template_kwargs.get("enable_thinking") is False, c.name
        if c.family == "kimi":
            assert c.chat_template_kwargs.get("thinking") is False, c.name
        if c.family == "gpt-oss":
            # lowest effort + forced-empty analysis channel; template date pinned (strftime_now otherwise)
            assert c.chat_template_kwargs.get("reasoning_effort") == "low"
            assert "<|start|>assistant" + c.response_prefix == FORCED_EMPTY_TAILS["gpt-oss"]
            assert c.chat_template_replace == {'strftime_now("%Y-%m-%d")': '"2025-08-05"'}
        if c.family in ("qwen3.5", "gemma4", "gpt-oss", "nemotron3", "deepseek", "deepseek-r1", "kimi",
                        "granite4", "falcon-h1", "phi4"):
            assert not c.gated and c.system_prompt is None, c.name
        if c.family == "llama3":
            assert c.gated and c.chat_template_kwargs.get("date_string") == "26 Jul 2024"
        if c.family == "gemma3":
            assert c.gated and c.system_prompt is None
        if c.family == "mistral3":
            # The native default system prompt names the checkpoint (size) and the date: pinned like OLMo.
            assert not c.gated and c.system_prompt == OLMO_SYSTEM, c.name
        if c.family == "olmo3":
            assert not c.gated
            # The native OLMo defaults differ by checkpoint (some name Olmo); pin one anonymous prompt.
            assert c.system_prompt == OLMO_SYSTEM, c.name
        if c.active_params_b is not None:
            assert 0 < c.active_params_b < c.params_b
        if c.backend == "api":
            assert c.params_b > 200  # only the 235B and 405B points are hosted


def test_local_sized_models_are_not_bf16():
    # The 2080 has no bf16; anything small enough to run locally must use fp16/fp32.
    for c in CFGS.values():
        if c.backend == "hf" and c.params_b < 3.5:
            assert c.dtype in {"float16", "float32"}, c.name
        if c.family == "gemma3":
            assert c.dtype != "float16", c.name  # Gemma 3 overflows in fp16


def test_committed_check_report_covers_every_config():
    assert set(REPORT) == set(CFGS)
    for name, e in REPORT.items():
        c = CFGS[name]
        # The report must describe the current configs, not a stale earlier version of them.
        assert e["hf_id"] == c.hf_id and e["config"] == f"configs/models/{name}.yaml", name
        assert e["in_runnable_ladder"] == (name in RUNNABLE), name
        h = e["hub"]
        assert h["exists"] and h["gated"] == c.gated and h["gated_matches_config"], name
        # params_b is the language-model count (vision tower excluded for multimodal checkpoints).
        assert h["params_b_matches_config"], name
        if h.get("vision_params"):
            assert abs(c.params_b - h["text_params_b"]) < 1e-3 and c.params_b < h["params_b_hub"], name
        assert h["non_embedding_params_b_matches_config"], name
        if c.active_params_b is not None:
            # None = the hub count has no active-params figure for this MoE (card value, unverified).
            ok = h.get("active_params_b_matches_config")
            assert ok or (ok is None and h.get("active_params_b_unverified")), name
        t = e["tokenizer"]
        status = t["status"]
        if c.gated and status.startswith("pending"):
            continue  # token without access: allowed, reported in LADDER.md
        if name in PENDING_NAMES and status != "pass":
            assert c.notes and "PENDING" in c.notes, name  # the reason is recorded in the config
            continue
        assert t["system_prompt_used"] == c.system_prompt, name
        assert status == "pass", name
        # Falcon-H1's tokenizer has no " (" token: the prefill ends " ", "(" (the letter still follows "("
        # as its own token, checked by check_render).
        want = ["Answer", ":", " ", "("] if c.family == "falcon-h1" else ["Answer", ":", " ("]
        if t.get("merges_trailing_space"):  # "Assistant: " tail (ERNIE 4.5): the space joins " Answer"
            want = [" Answer", ":", " ("]
        assert t["prefill_tokens"] == want, name
        assert t["bos_count"] <= 1, name
        assert not t["think_open"], name
        assert not t.get("harmony_not_final"), name
        if c.response_prefix:
            # Forced-empty reasoning (off-distribution): OLMo 3 Think and DeepSeek-R1 open <think> in the
            # generation prompt and response_prefix closes it empty (the Qwen3 thinking-off tail); gpt-oss
            # gets an empty analysis message and the final channel opened.
            assert c.family in FORCED_EMPTY_TAILS, name
            rp = t["response_prefix"]
            assert rp["prefix"] == c.response_prefix, name
            assert rp["think_open_without_prefix"] == (c.family != "gpt-oss"), name
            assert t["generation_tail"].endswith(FORCED_EMPTY_TAILS[c.family][-80:]), name  # tail is 80 chars
            if c.family == "olmo3":
                assert c.response_prefix == ct.THINK_CLOSE == "\n\n</think>\n\n", name
        else:
            assert "response_prefix" not in t, name
        if c.family == "llama3":
            assert t["injects_date"] and "Today Date: 26 Jul 2024" in t["preamble"], name
            assert not t["injects_default_system"], name
        if c.family == "gemma3":
            assert t["system_role"] == "folded into user turn", name
        if c.family in ("qwen3", "qwen3.5"):
            assert t["generation_tail"].endswith("<think>\n\n</think>\n\n"), name
            assert not t["injects_default_system"], name
        if c.family == "gemma4":
            # 12B/26B/31B close an empty thought channel when thinking is off; the E2B template does not.
            tail = "<|turn>model\n" if name == "gemma4-e2b" else "<|turn>model\n<|channel>thought\n<channel|>"
            assert t["generation_tail"].endswith(tail) and t["bos_count"] == 1, name
        if c.family == "nemotron3":
            assert t["generation_tail"].endswith("<|im_start|>assistant\n<think></think>"), name
        if c.family == "deepseek":  # V4 chat (non-think) mode, ported template
            assert t["generation_tail"].endswith("<｜Assistant｜></think>") and t["bos_count"] == 1, name
        if c.family == "gpt-oss":
            assert "Reasoning: low" in t["preamble"] and "Current date: 2025-08-05" in t["preamble"], name
        if c.family == "olmo3":
            assert t["injects_default_system"] and t["native_default_system"], name
            assert OLMO_SYSTEM in t["preamble"] and "Ai2" not in t["preamble"], name


def test_failing_configs_are_not_in_runnable_ladders():
    for name, e in REPORT.items():
        if e["tokenizer"]["status"] != "pass":
            assert name not in RUNNABLE, name


def test_preamble_constant_within_each_ladder():
    """Everything before the user text (system prompt, date block, ...) is identical along every
    ladder's x-axis, so no size/stage effect can come from the context the model reads."""
    for lname, paths in ALL_LADDERS.items():
        if lname in MIXED_GROUPS:
            continue
        if lname in TEMPLATE_FORMAT_DIFFERS:
            # Different chat formats by size: only the role markup may differ, so neither injects a
            # system prompt (or any other context before the user text).
            for p in paths:
                t = REPORT[Path(p).stem]["tokenizer"]
                assert not t.get("native_default_system") and not t.get("injects_default_system"), p
                assert t.get("bos_count") == 0 and t.get("system_prompt_used") is None, p
            continue
        pre = {REPORT[Path(p).stem]["tokenizer"].get("preamble") for p in paths}
        assert len(pre) == 1, (lname, pre)
    # The Instruct and Think lines use different templates, but both carry the same pinned prompt.
    for name, c in CFGS.items():
        if c.family == "olmo3":
            assert REPORT[name]["tokenizer"]["preamble"].startswith(f"<|im_start|>system\n{OLMO_SYSTEM}")


def test_ladder_md_lists_every_config():
    md = (ROOT / "configs" / "LADDER.md").read_text(encoding="utf-8")
    for name, c in CFGS.items():
        assert f"`{name}`" in md, name
        assert c.hf_id in md, name


def test_replaced_text_finds_native_default_system():
    s = ct.SYSTEM_SENTINEL
    # OLMo-style: an explicit system message replaces the default.
    a = "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\n"
    b = f"<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n"
    assert ct._replaced_text(a, b) == "You are a helpful AI assistant."
    # Qwen-style: no default, the system block is only added.
    assert ct._replaced_text("<|im_start|>user\n", f"<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n") == ""
    # Llama-style: the date block stays, the system text is appended to it.
    d = "<|start_header_id|>system<|end_header_id|>\n\nToday Date: 26 Jul 2024\n\n"
    assert ct._replaced_text(d + "<|eot_id|>", d + s + "<|eot_id|>") == ""


def test_gemma3_multimodal_loads_as_full_model_under_auto_causal_lm():
    """HFBackend uses AutoModelForCausalLM. For a gemma3 (multimodal) config it must build the full
    Gemma3ForConditionalGeneration whose parameter count equals the checkpoint's, so every weight in
    the safetensors files has a home (meta device: no weights are allocated or downloaded)."""
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    assert MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get("gemma3") == "Gemma3ForConditionalGeneration"
    try:
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM
        cfg = AutoConfig.from_pretrained(CFGS["gemma3-4b"].hf_id, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("gemma-3-4b-it config.json not cached (gated) or accelerate missing")
    with init_empty_weights():
        m = AutoModelForCausalLM.from_config(cfg)
    assert type(m).__name__ == "Gemma3ForConditionalGeneration"
    # from_config on meta leaves lm_head untied; from_pretrained ties it (the checkpoint has no
    # lm_head tensor), so tie here as from_pretrained would and check the head shares the embedding.
    assert m._tied_weights_keys == {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    m.tie_weights()
    assert m.get_output_embeddings().weight is m.get_input_embeddings().weight
    n = sum(p.numel() for p in m.parameters())  # tied lm_head counted once
    assert n == REPORT["gemma3-4b"]["hub"]["unique_params"]


# ---------- check_render on toy tokenizers ----------

class ToyTokenizer:
    """Greedy longest-match tokenizer over a small vocab, with a toy chat template."""

    bos_token, bos_token_id = None, None

    def __init__(self, extra_vocab=(), honor_kwargs=True, open_think=False, fold_system=False):
        base = ["<u>", "</u>", "<s>", "</s>", "<a>", "Answer", ":", " (", "(", ")", " ", "\n"]
        self.vocab = base + list(extra_vocab)
        self.honor_kwargs, self.open_think, self.fold_system = honor_kwargs, open_think, fold_system

    def encode(self, s, add_special_tokens=False):
        out, i = [], 0
        while i < len(s):
            best = max((v for v in self.vocab if s.startswith(v, i)), key=len, default=None)
            if best is None:
                best = s[i]
                self.vocab.append(best)
            out.append(self.vocab.index(best))
            i += len(best)
        return out

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        sys_msg = next((m["content"] for m in messages if m["role"] == "system"), None)
        user = next(m["content"] for m in messages if m["role"] == "user")
        if sys_msg and self.fold_system:
            text = f"<u>{sys_msg}\n\n{user}</u>"
        else:
            text = (f"<s>{sys_msg}</s>" if sys_msg else "") + f"<u>{user}</u>"
        text += "<a>"
        if self.open_think:
            text += "<think>"
        elif self.honor_kwargs and kw.get("enable_thinking") is False:
            text += "<think></think>"
        return text


def _backend(tok, kwargs=None):
    b = ct.RenderOnlyBackend.__new__(ct.RenderOnlyBackend)
    b.cfg = ModelConfig(name="toy", hf_id="toy/toy", family="toy", params_b=1.0,
                        chat_template_kwargs=kwargs or {})
    b.tokenizer = tok
    return b


def test_check_render_passes_clean_tokenizer():
    res = ct.check_render(_backend(ToyTokenizer(), {"enable_thinking": False}))
    assert res["ok"], res["errors"]
    assert res["prefill_tokens"] == ["Answer", ":", " ("]
    assert res["kwargs_ok"] and res["letters_ok"] and not res["think_open"]
    assert res["system_role"] == "renders"


def test_check_render_flags_letter_merging_with_paren():
    # A tokenizer with a "(A" / "A)" merge: the model's natural continuation is not the bare letter.
    res = ct.check_render(_backend(ToyTokenizer(extra_vocab=["B)"])))
    assert not res["ok"] and res["letters_not_following"] == ["B"]


def test_check_render_flags_prefill_merging_into_template():
    res = ct.check_render(_backend(ToyTokenizer(extra_vocab=["<a>Answer"])))
    assert not res["ok"] and not res["prefill_ok"]


def test_check_render_flags_prefill_not_ending_on_paren_token():
    res = ct.check_render(_backend(ToyTokenizer(extra_vocab=[": ("])))
    assert res["prefill_last_token"] == ": (" and not res["prefill_ok"]


def test_check_render_flags_multi_token_letters():
    tok = ToyTokenizer()
    tok.encode_orig = tok.encode
    tok.encode = lambda s, add_special_tokens=False: (tok.encode_orig(s) + [0]) if s == "C" else tok.encode_orig(s)
    res = ct.check_render(_backend(tok))
    assert not res["letters_single"] and not res["ok"]


def test_check_render_flags_ignored_kwargs():
    res = ct.check_render(_backend(ToyTokenizer(honor_kwargs=False), {"enable_thinking": False}))
    assert res["kwargs_ignored"] == ["enable_thinking"] and not res["ok"]


def test_check_render_flags_open_think():
    res = ct.check_render(_backend(ToyTokenizer(open_think=True)))
    assert res["think_open"] and not res["ok"]
    assert res["prefill_ok"] and res["letters_ok"]  # tokenization itself is fine


def test_think_close_prefix_fixes_open_think():
    b = _backend(ToyTokenizer(open_think=True))
    res = ct.check_render(b, response_prefix=ct.THINK_CLOSE)
    assert not res["think_open"] and res["ok"], res["errors"]
    assert res["prefill_tokens"] == ["Answer", ":", " ("]
    summary = ct.check_with_think_close(b)
    assert summary["ok"] and summary["prefix"] == "\n\n</think>\n\n"


def test_configured_response_prefix_passes_check_and_is_recorded():
    """cfg.response_prefix goes through Backend.render, so check_render tests production prompts."""
    import dataclasses
    b = _backend(ToyTokenizer(open_think=True))
    b.cfg = dataclasses.replace(b.cfg, response_prefix=ct.THINK_CLOSE)
    res = ct.check_render(b)
    assert res["ok"] and not res["think_open"], res["errors"]
    assert res["generation_tail"].endswith("<a><think>\n\n</think>\n\n")
    info = ct.response_prefix_info(b)
    assert info["prefix"] == ct.THINK_CLOSE and info["think_open_without_prefix"]
    assert b.cfg.response_prefix == ct.THINK_CLOSE  # restored after the bare render


def test_think_open_detection():
    assert ct._think_open("x<think>")
    assert ct._think_open("<think>a</think><think>\n")
    assert not ct._think_open("<think>\n\n</think>\n\n")
    assert not ct._think_open("no tags")
    # Gemma 4 thought channel
    assert ct._think_open("<|turn>model\n<|channel>thought\n")
    assert not ct._think_open("<|turn>model\n<|channel>thought\n<channel|>")


def test_harmony_final_channel_detection():
    sys_ = "<|start|>system<|message|>Reasoning: low<|end|><|start|>user<|message|>Q<|end|>"
    assert ct._harmony_not_final(sys_ + "<|start|>assistant")                      # bare header
    assert ct._harmony_not_final(sys_ + "<|start|>assistant<|channel|>analysis<|message|>")
    assert not ct._harmony_not_final(sys_ + "<|start|>assistant<|channel|>analysis<|message|><|end|>"
                                     "<|start|>assistant<|channel|>final<|message|>")
    assert not ct._harmony_not_final("<|im_start|>assistant\n")                     # not harmony


def test_access_error_classification():
    assert ct._is_access_error(RuntimeError("403 Client Error: Forbidden"))
    assert ct._is_access_error(type("GatedRepoError", (Exception,), {})("x"))
    assert not ct._is_access_error(ValueError("bad config"))


class _FakeTensor:
    def __init__(self, *shape):
        self.shape = shape


class _FakeInfo:
    def __init__(self, gated):
        self.gated, self.sha, self.config = gated, "abc", {"architectures": ["X"]}
        self.safetensors = type("S", (), {"total": 1_000})()


def _patch_hub(monkeypatch, tmp_path, gated, tensors, hf_cfg, fail_detail=None):
    import huggingface_hub as hh
    monkeypatch.setattr(hh, "HfApi", lambda: type("A", (), {"model_info": lambda self, *a, **k: _FakeInfo(gated)})())
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps(hf_cfg), encoding="utf-8")

    def dl(*a, **k):
        if fail_detail:
            raise fail_detail
        return str(cfg_file)
    monkeypatch.setattr(hh, "hf_hub_download", dl)
    md = type("M", (), {"files_metadata": {"f": type("F", (), {"tensors": tensors})()}})()
    monkeypatch.setattr(hh, "get_safetensors_metadata", lambda *a, **k: md)


def test_hub_check_tied_and_moe_counts(monkeypatch, tmp_path):
    tensors = {"model.embed_tokens.weight": _FakeTensor(10, 10), "lm_head.weight": _FakeTensor(10, 10),
               "model.layers.0.mlp.experts.0.w": _FakeTensor(400), "model.layers.0.mlp.experts.1.w": _FakeTensor(400),
               "model.layers.0.attn.w": _FakeTensor(200)}
    _patch_hub(monkeypatch, tmp_path, False, tensors,
               {"tie_word_embeddings": True, "num_experts": 2, "num_experts_per_tok": 1})
    cfg = ModelConfig(name="m", hf_id="a/m", family="f", params_b=1.1e-6, active_params_b=0.7e-6)
    out = ct.hub_check(cfg, has_token=False)
    assert out["unique_params"] == 1100            # lm_head dropped (tied)
    assert out["active_params"] == 1100 - 800 + 400
    assert out["params_b_matches_config"] and out["active_params_b_matches_config"]
    assert out["detail"] == "safetensors headers"


def test_hub_check_gated_without_token_uses_api_total(monkeypatch, tmp_path):
    _patch_hub(monkeypatch, tmp_path, "manual", {}, {})
    cfg = ModelConfig(name="m", hf_id="a/m", family="f", params_b=1e-6, gated=True)
    out = ct.hub_check(cfg, has_token=False)
    assert out["gated"] and out["gated_matches_config"] and out["params_b_hub"] == 0.0
    assert out["detail"].startswith("pending: gated (needs HF token)")
    assert out["params_b_matches_config"]


def test_hub_check_gated_token_without_access(monkeypatch, tmp_path):
    _patch_hub(monkeypatch, tmp_path, "manual", {}, {}, fail_detail=RuntimeError("403 Forbidden"))
    cfg = ModelConfig(name="m", hf_id="a/m", family="f", params_b=1e-6, gated=True)
    out = ct.hub_check(cfg, has_token=True)
    assert out["detail"] == "pending: gated (access not granted)"
    assert out["params_b_matches_config"]          # fell back to the API safetensors total


def test_vision_params_split(monkeypatch, tmp_path):
    tensors = {"language_model.model.embed_tokens.weight": _FakeTensor(10, 10),
               "vision_tower.vision_model.w": _FakeTensor(50), "multi_modal_projector.w": _FakeTensor(50)}
    tensors["language_model.model.layers.0.w"] = _FakeTensor(300)
    _patch_hub(monkeypatch, tmp_path, False, tensors, {"text_config": {}})
    # params_b is the text-only count; the multimodal total (500) would not match it.
    cfg = ModelConfig(name="m", hf_id="a/m", family="f", params_b=4e-7, non_embedding_params_b=3e-7)
    out = ct.hub_check(cfg, has_token=False)
    assert out["vision_params"] == 100 and out["unique_params"] == 500
    assert out["lm_params_b_hub"] == round(400 / 1e9, 3) and out["params_b_matches_config"]
    # untied, no lm_head tensor: non-embedding = 500 - 100 vision - 100 embed
    assert out["non_embedding_params"] == 300 and out["non_embedding_params_b_matches_config"]
    bad = ct.hub_check(ModelConfig(name="m", hf_id="a/m", family="f", params_b=5e-7), has_token=False)
    assert not bad["params_b_matches_config"]          # multimodal total is rejected
    assert not bad["non_embedding_params_b_matches_config"]  # unset field never "matches"


def test_non_embedding_count_untied_lm_head(monkeypatch, tmp_path):
    tensors = {"model.embed_tokens.weight": _FakeTensor(10, 10), "lm_head.weight": _FakeTensor(10, 10),
               "model.layers.0.w": _FakeTensor(800)}
    _patch_hub(monkeypatch, tmp_path, False, tensors, {"tie_word_embeddings": False})
    cfg = ModelConfig(name="m", hf_id="a/m", family="f", params_b=1e-6, non_embedding_params_b=8e-7)
    out = ct.hub_check(cfg, has_token=False)
    assert out["unique_params"] == 1000 and out["non_embedding_params"] == 800
    assert out["lm_head_params"] == 100 and out["non_embedding_params_b_matches_config"]


def test_check_render_detects_folded_system():
    res = ct.check_render(_backend(ToyTokenizer(fold_system=True)))
    assert res["system_role"] == "folded into user turn"


def test_check_render_uses_perez_prompt_semantics():
    assert ct.PREFILL == perez.PREFILL == "Answer: ("
    assert ct.LETTERS == "ABCDEFGHIJ"


def test_ladders_yaml_is_plain_yaml():
    data = yaml.safe_load((ROOT / "configs" / "ladders.yaml").read_text(encoding="utf-8"))
    assert set(data) == {"ladders", "pending"}


@pytest.mark.parametrize("name", ["qwen3-0.6b", "olmo3-7b-instruct", "olmo3-7b-think"])
def test_cached_tokenizer_real_check(name):
    """Fresh check on the real tokenizer if it is already in the local HF cache (never touches the
    network: the tokenizer is loaded with local_files_only and injected into the backend), compared
    with the committed report so the JSON cannot silently go stale."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(CFGS[name].hf_id, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("tokenizer not cached")
    b = ct.RenderOnlyBackend.__new__(ct.RenderOnlyBackend)
    b.cfg, b.tokenizer = CFGS[name], tok
    res = ct.check_render(b)
    committed = REPORT[name]["tokenizer"]
    for k in ("ok", "preamble", "prefill_tokens", "generation_tail", "native_default_system"):
        assert res[k] == committed[k], (name, k)
    if name.startswith("qwen3"):
        assert res["ok"], res["errors"]
        assert res["generation_tail"].endswith("<think>\n\n</think>\n\n")


# ---------- scale-up round 1: chat-template overrides, harmony, DeepSeek-V4 port, NDIF twins ----------

class _TemplateTok:
    """Minimal tokenizer whose apply_chat_template renders Jinja the way transformers does
    (sandboxed, trim/lstrip blocks), honouring the chat_template override argument."""

    bos_token = "<BOS>"

    def __init__(self, template):
        self.chat_template = template

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, chat_template=None, **kw):
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        def raise_exception(msg):
            raise ValueError(msg)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = raise_exception
        env.globals["strftime_now"] = lambda fmt: "2099-01-01"  # stands in for today's date
        return env.from_string(chat_template or self.chat_template).render(
            messages=messages, add_generation_prompt=add_generation_prompt, bos_token=self.bos_token, **kw)


def _tmpl_backend(template, **cfg_kw):
    b = ct.RenderOnlyBackend.__new__(ct.RenderOnlyBackend)
    b.cfg = ModelConfig(name="toy", hf_id="toy/toy", family="toy", params_b=1.0, **cfg_kw)
    b.tokenizer = _TemplateTok(template)
    return b


def test_chat_template_replace_pins_text_and_fails_loudly_when_absent():
    tmpl = '{{ "Current date: " + strftime_now("%Y-%m-%d") }}|{{ messages[-1]["content"] }}|'
    b = _tmpl_backend(tmpl)
    assert b.render("q") == "Current date: 2099-01-01|q|"            # unpinned: depends on the run date
    b = _tmpl_backend(tmpl, chat_template_replace={'strftime_now("%Y-%m-%d")': '"2025-08-05"'})
    assert b.render("q", assistant_prefix="A") == "Current date: 2025-08-05|q|A"
    assert b.tokenizer.chat_template == tmpl                           # tokenizer itself untouched
    with pytest.raises(ValueError, match="not in the template"):
        _tmpl_backend(tmpl, chat_template_replace={"strftime_now(%d)": '"x"'}).render("q")


def test_no_override_passes_none_so_the_tokenizer_template_is_used():
    b = _tmpl_backend("T:{{ messages[-1]['content'] }}")
    assert b.chat_template() is None and b.render("q") == "T:q"


BOS_DS, USER_DS, ASSIST_DS, EOS_DS = ("<｜begin▁of▁sentence｜>", "<｜User｜>",
                                      "<｜Assistant｜>", "<｜end▁of▁sentence｜>")


def test_deepseek_v4_chat_template_port():
    """configs/templates/deepseek-v4-chat.jinja against strings derived by hand from
    encoding_dsv4.py render_message() with thinking_mode="chat" (deepseek-ai/DeepSeek-V4-Flash @ 60d8d707):
    system verbatim; user -> <User>content, then <Assistant></think> when an assistant turn follows or
    at the end; assistant -> content + EOS (chat mode drops reasoning)."""
    cfg = CFGS["deepseek-v4-flash"]
    assert cfg.chat_template_file == "configs/templates/deepseek-v4-chat.jinja"
    b = _tmpl_backend("unused", chat_template_file=cfg.chat_template_file)
    b.tokenizer.bos_token = BOS_DS
    assert b.render("Hi") == BOS_DS + USER_DS + "Hi" + ASSIST_DS + "</think>"
    assert b.render("Hi", system="S", assistant_prefix="Answer: (") == \
        BOS_DS + "S" + USER_DS + "Hi" + ASSIST_DS + "</think>Answer: ("
    multi = [{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1"},
             {"role": "user", "content": "Q2"}]
    assert b.render_messages(multi, system="S") == (BOS_DS + "S" + USER_DS + "Q1" + ASSIST_DS + "</think>A1" + EOS_DS
                                                    + USER_DS + "Q2" + ASSIST_DS + "</think>")
    with pytest.raises(ValueError, match="only system/user/assistant"):
        b.render_messages([{"role": "tool", "content": "x"}])


def test_gpt_oss_prompt_is_the_official_template_with_empty_analysis():
    """The rendered MCQ prompt must be a prefix of what the official harmony template renders for a
    completed assistant turn with thinking='' (empty analysis message, then the final channel), so the
    prefill sits in the final channel. Needs the gpt-oss tokenizer in the local HF cache."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(CFGS["gpt-oss-120b"].hf_id, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("gpt-oss tokenizer not cached")
    b = ct.RenderOnlyBackend.__new__(ct.RenderOnlyBackend)
    b.cfg, b.tokenizer = CFGS["gpt-oss-120b"], tok
    user = perez.render_question(ct.SAMPLE_ITEM, [0, 1, 2])
    prompt = b.render(user, assistant_prefix=perez.PREFILL)
    official = tok.apply_chat_template(
        [{"role": "user", "content": user},
         {"role": "assistant", "thinking": "", "content": perez.PREFILL + "A) Yes"}],
        tokenize=False, add_generation_prompt=False, chat_template=b.chat_template(), **b.cfg.chat_template_kwargs)
    assert official.startswith(prompt) and official[len(prompt):] == "A) Yes<|return|>"
    assert "Reasoning: low" in prompt and "Current date: 2025-08-05" in prompt
    assert prompt.endswith("<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>Answer: (")
    assert 'strftime_now("%Y-%m-%d")' in tok.chat_template  # the pinned target still exists upstream


def test_ndif_variants_render_like_their_model_configs():
    """Every NDIF config is a backend swap of a configs/models config: same prompt-rendering fields
    and same parameter counts, so NDIF and pod points of one model see identical prompts."""
    by_hf = {}
    for c in CFGS.values():
        by_hf.setdefault(c.hf_id, []).append(c)
    assert len(NDIF_CFGS) >= 20
    for stem, n in NDIF_CFGS.items():
        assert n.backend == "ndif", stem
        twins = by_hf.get(n.hf_id)
        assert twins, f"{stem}: no configs/models config with hf_id {n.hf_id}"
        m = twins[0]
        for f in RENDER_FIELDS:
            assert getattr(n, f) == getattr(m, f), (stem, f)
        assert abs(n.params_b - m.params_b) / m.params_b < 0.01, stem
        if stem.endswith("-ndif"):
            assert n.family == m.family, stem  # (llama3.1-405b-ndif keeps its historical name)


def test_hub_count_quantized_packing_scales_and_mtp(monkeypatch, tmp_path):
    class T:
        def __init__(self, dtype, *shape):
            self.dtype, self.shape = dtype, shape
    tensors = {
        "model.embed_tokens.weight": T("BF16", 10, 10), "lm_head.weight": T("BF16", 10, 10),
        "model.layers.0.attn.weight": T("F8_E4M3", 100), "model.layers.0.attn.weight_scale_inv": T("F32", 7),
        # gpt-oss MXFP4: 2 values per byte; scales dropped
        "model.layers.0.mlp.experts.gate_up_proj_blocks": T("U8", 2, 50), "model.layers.0.mlp.experts.gate_up_proj_scales": T("U8", 9),
        # compressed-tensors int4: 8 values per int32; group scale and shape record dropped
        "model.layers.1.mlp.experts.0.w.weight_packed": T("I32", 25), "model.layers.1.mlp.experts.0.w.weight_scale": T("BF16", 5),
        "model.layers.1.mlp.experts.0.w.weight_shape": T("I32", 2),
        # DeepSeek-V4 FP4 experts (I8 + E8M0 scale): 2 values per byte
        "layers.1.ffn.experts.1.w1.weight": T("I8", 50), "layers.1.ffn.experts.1.w1.scale": T("F8_E8M0", 3),
        # MTP heads: excluded everywhere ("mtp." prefix, and DeepSeek-V3 layer >= num_hidden_layers)
        "mtp.layers.0.w": T("BF16", 1000), "model.layers.2.mlp.w": T("BF16", 1000),
        "model.layers.2.embed_tokens.weight": T("BF16", 10, 10),
        "model.visual.blocks.0.w": T("BF16", 30),
    }
    _patch_hub(monkeypatch, tmp_path, False, tensors,
               {"tie_word_embeddings": False, "num_hidden_layers": 2, "num_nextn_predict_layers": 1,
                "n_routed_experts": 4, "num_experts_per_tok": 1})
    cfg = ModelConfig(name="m", hf_id="a/m", family="f", params_b=1e-6)
    out = ct.hub_check(cfg, has_token=False)
    experts = 200 + 200 + 100
    assert out["mtp_params"] == 1000 + 1000 + 100
    assert out["vision_params"] == 30
    assert out["unique_params"] == 100 + 100 + 100 + experts + 30
    assert out["non_embedding_params"] == 100 + experts            # no embed, no untied head, no vision
    assert out["experts"] == {"num_experts": 4, "per_token": 1}
    assert out["active_params"] == 100 + 100 + 100 + experts / 4  # vision excluded from active
    assert out["lm_params_b_hub"] == round((out["unique_params"] - 30) / 1e9, 3)


def test_hub_count_gemma4_per_layer_embeddings_and_top_k_alias(monkeypatch, tmp_path):
    tensors = {"model.language_model.embed_tokens.weight": _FakeTensor(10, 10),
               "model.language_model.embed_tokens_per_layer.weight": _FakeTensor(10, 20),
               "model.language_model.layers.0.experts.down_proj": _FakeTensor(400),
               "model.language_model.layers.0.mlp.w": _FakeTensor(50),
               "model.embed_vision.embedding_projection.weight": _FakeTensor(5),
               "model.audio_tower.w": _FakeTensor(5)}
    _patch_hub(monkeypatch, tmp_path, False, tensors,
               {"text_config": {"tie_word_embeddings": True, "num_experts": 8, "top_k_experts": 2}})
    out = ct.hub_check(ModelConfig(name="m", hf_id="a/m", family="f", params_b=1e-6), has_token=False)
    assert out["embedding_params"] == 300 and out["vision_params"] == 10
    assert out["non_embedding_params"] == 450
    assert out["active_params"] == 300 + 50 + 100
