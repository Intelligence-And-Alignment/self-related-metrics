"""Build Tables A1/A2 (roster, OLMo stage checkpoints) and Table A3 data (template overrides) from the repo.
Read-only on the repo. Writes roster_A1.csv, olmo_A2.csv and tables_A.md into the appendix folder."""
import glob, json
import sys
from pathlib import Path

for _up in Path(__file__).resolve().parents:   # repo root: private SelfModelScaling/ or public <repo>/
    if (_up / "smbattery").is_dir() or (_up / "battery" / "smbattery").is_dir():
        break
sys.path.insert(0, str(_up / "battery" if (_up / "battery").is_dir() else _up))
from smbattery import paths as PT  # noqa: E402
import pandas as pd, yaml  # noqa: E402

PKG = PT.ROOT.as_posix()   # battery/configs/ live beside the package

FAMILY_LABEL = {
    "apertus": "Apertus", "deepseek": "DeepSeek V4", "ernie4.5": "ERNIE 4.5", "exaone4": "EXAONE 4.0",
    "falcon-h1": "Falcon-H1", "gemma3": "Gemma 3", "gemma4": "Gemma 4", "gpt-oss": "gpt-oss",
    "granite4": "Granite 4.2", "hy3": "Hy3", "ling3": "Ling 3.0", "llama3": "Llama 3.x", "llama4": "Llama 4",
    "mistral3": "Mistral 3", "nemotron3": "Nemotron 3", "nemotron3.5": "Nemotron 3.5", "olmo3": "OLMo 3",
    "phi4": "Phi-4", "qwen3": "Qwen3", "qwen3.5": "Qwen3.5",
}

tidy = pd.read_csv(PT.table("tidy.csv"))
tok = json.load(open(f"{PKG}/configs/tokenizer_checks.json", encoding="utf-8"))
cfgs = {}
for f in glob.glob(f"{PKG}/configs/models/*.yaml"):
    d = yaml.safe_load(open(f, encoding="utf-8"))
    cfgs[d["name"]] = d

# Revisions actually run: ladder manifests (vLLM runs), keyed by hf_id; cross-checked with tokenizer_checks.
man_rev = {}
for f in glob.glob(f"{PT.RUN_METADATA.as_posix()}/**/ladder_manifest.jsonl", recursive=True):
    if "smoke" in f.replace("\\", "/"):
        continue
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if r.get("revision"):
            man_rev.setdefault(r["hf_id"], set()).add(r["revision"])

# Venue from tidy source paths (fit/model rows; pod wins over NDIF in collect, so NDIF rows = tasks NDIF supplied).
src = tidy.source.fillna("").map(lambda x: x.replace(chr(92), "/"))
tidy["root"] = src.str.extract(r"(?:^|/)results/(modal|runpod|ndif)/")[0]
tidy["hfb"] = src.str.contains("__hf-")

# Real weight precision (tidy `quant` mislabels Maverick and gpt-oss; see STYLE facts).
WEIGHTS = {
    "llama3.1-405b-fp8": "FP8 (official)", "qwen3.5-397b-a17b-fp8": "FP8 (official)", "hy3-fp8": "FP8 (official)",
    "mistral-medium-3.5-128b": "FP8 (official)", "llama4-maverick-fp8": "FP8 (official)",
    "deepseek-v4-flash": "FP8 + FP4 experts (native)", "ernie4.5-300b-a47b": "FP8 (converted at load)",
    "gpt-oss-20b": "MXFP4 experts (native)", "gpt-oss-120b": "MXFP4 experts (native)",
}
GPU = {"modal": "Modal"}

def venue(m):
    x = tidy[tidy.model == m]
    roots = set(x.root.dropna())
    base = "Modal" if "modal" in roots else "RunPod"
    extra = []
    nd = x[x.root == "ndif"].behaviour.unique().tolist()
    if nd:
        extra.append("NDIF")
    # HF-transformers probe runs (B5p) were on RunPod pods; listed in Section A3, not in this column.
    return " + ".join([base] + extra)

def rev(m):
    d = cfgs[m]
    shas = man_rev.get(d["hf_id"], set())
    tsha = tok.get(m, {}).get("hub", {}).get("sha")
    r = d.get("revision") or (sorted(shas)[0] if len(shas) == 1 else None) or tsha
    assert r, m
    if shas:
        assert shas == {r}, (m, shas, r)
    if tsha:
        assert tsha == r, (m, tsha, r)
    return r

meta = tidy.drop_duplicates("model").set_index("model")
rows = []
for m, r in meta.iterrows():
    d = cfgs[m]
    rows.append(dict(
        model=m, is_main=bool(r.is_main), family=r.family, family_label=FAMILY_LABEL[r.family], hf_id=d["hf_id"],
        revision=rev(m)[:7], revision_full=rev(m), non_emb_b=r.non_embedding_params_b, total_b=r.params_b,
        arch=("MoE" if r.is_moe else "dense"), active_b=r.active_params_b,
        weights=WEIGHTS.get(m, "bf16"), tidy_quant=r.quant, stage=r.stage, variant=r.variant, venue=venue(m)))
df = pd.DataFrame(rows)

fit = df[df.is_main].copy()
assert len(fit) == 60 and fit.family.nunique() == 20, (len(fit), fit.family.nunique())
fam_order = fit.groupby("family").non_emb_b.min().sort_values().index  # families by smallest member
fit["fo"] = fit.family_label.str.lower()
fit = fit.sort_values(["fo", "non_emb_b"]).drop(columns="fo")
fit.drop(columns=["is_main"]).to_csv(PT.table("roster_A1.csv"), index=False)

olmo = df[(df.family == "olmo3")].copy()
olmo["size"] = olmo.model.str.extract(r"-(7b|32b)-")[0].str.upper()
olmo["track"] = olmo.model.str.contains("think").map({True: "Think", False: "Instruct"})
stage_map = {"sft": "SFT", "dpo": "DPO", "rlvr": "RLVR (final)", "instruct": "RLVR (final)", "rlvr-extended": "RLVR extended"}
olmo["stage_l"] = olmo.stage.map(stage_map)
so = {"SFT": 0, "DPO": 1, "RLVR (final)": 2, "RLVR extended": 3}
olmo = olmo.sort_values(["size", "track", "stage_l"], key=lambda s: s.map(so) if s.name == "stage_l" else (s.map({"7B": 0, "32B": 1}) if s.name == "size" else s))
olmo.to_csv(PT.table("olmo_A2.csv"), index=False)

def fmt(x):
    return f"{x:.3f}" if x < 10 else (f"{x:.2f}" if x < 100 else f"{x:.1f}")

lines = ["Table A1 rows:", "", "| Family | Model | Hugging Face repo | Revision | Non-emb. params (B) | Total params (B) | Arch | Weights | Venue |",
         "|---|---|---|---|---|---|---|---|---|"]
for _, r in fit.iterrows():
    arch = r.arch if r.arch == "dense" else f"MoE ({fmt(r.active_b)} active)"
    lines.append(f"| {r.family_label} | {r.model} | `{r.hf_id}` | `{r.revision}` | {fmt(r.non_emb_b)} | {fmt(r.total_b)} | {arch} | {r.weights} | {r.venue} |")
lines += ["", "Table A2 rows:", "", "| Size | Track | Stage | Model | Hugging Face repo | Revision | In fit set |", "|---|---|---|---|---|---|---|"]
for _, r in olmo.iterrows():
    lines.append(f"| {r['size']} | {r.track} | {r.stage_l} | {r.model} | `{r.hf_id}` | `{r.revision}` | {'yes' if r.is_main else 'no'} |")

# Template / system-prompt overrides, all configs that ran.
lines += ["", "Config overrides (models in tidy):", ""]
for m in sorted(df.model):
    d = cfgs[m]
    keep = {k: d.get(k) for k in ("chat_template_kwargs", "chat_template_replace", "chat_template_file", "system_prompt",
                                  "response_prefix", "vllm_kwargs", "tokenizer_kwargs", "quantization", "trust_remote_code")
            if d.get(k) not in (None, {}, [], "")}
    lines.append(f"- {m}: {json.dumps(keep, ensure_ascii=False)}")
lines += ["", f"fit models: {len(fit)}, families: {fit.family.nunique()}, MoE: {(fit.arch=='MoE').sum()}",
          f"non-emb range {fit.non_emb_b.min()}-{fit.non_emb_b.max()}, total range {fit.total_b.min()}-{fit.total_b.max()}",
          f"family sizes: {fit.family.value_counts().to_dict()}",
          f"venues: {fit.venue.value_counts().to_dict()}",
          f"tidy quant vs weights: {fit.groupby(['tidy_quant','weights']).size().to_dict()}"]
open(PT.table("tables_A.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines[-6:]))
