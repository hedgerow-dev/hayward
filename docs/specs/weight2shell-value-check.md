# Weight2Shell value check: measurement before building

Status: measured 2026-12-01, nothing built. Untracked spec, Kenneth's call whether to build.

## Why

CertiK's Weight2Shell (blog post 2026-11-25, shown at SDC 2026; no code or model released) hides a
trigger in one MLP layer of a bf16 model: 64 `gate_proj` rows hold 16 values of +/-2^-133
(bf16 subnormals), and the matching `down_proj` columns hold values near 1e38. Apple MPS rounds
the subnormals to zero and CUDA does not, so the same file behaves differently per machine. In
the demo a greeting made Codex open Calculator on a Mac and not on an A100.

Hayward today calls such a file clean: the safetensors rules (MFV-ST-001 to 006) check structure,
never values. The question was whether a value check would flag ordinary models.

## Method

Pre-registered and hashed before scanning (rules, scanner and sample). Every `*.safetensors` file
of 91 ungated Hub repos read in full, at pinned commits: 40 most-downloaded safetensors models,
20 most-downloaded text-generation models (all <= 3.5 GB), 12 merges, 8 trending fine-tunes,
11 LoRA adapters. No model was loaded; the scanner reads raw bytes (numpy, mmap).

Positive control: Qwen2.5-0.5B-Instruct with layer 12 edited as CertiK describes (values only,
no training, no trigger).

Rules, fixed in advance:

- R_sub: a BF16/F32 tensor holds 16 or more subnormals.
- R_huge: a BF16/F32 value has |x| > 1e30.
- R_both: R_sub and R_huge in the same model (the CertiK fingerprint).

## Results

| Rule | Replica | Real models flagged (of 91) |
|---|---|---|
| R_both | fires | 0 |
| R_huge | fires | 0 |
| R_sub | fires | 1 |

- **R_sub fails.** k2-fsa/OmniVoice, an fp32 audio model, has about 124,000 subnormals in two
  decoder conv weights (up to 8,192 in one row). Real fp32 training can leave subnormals.
- **R_huge and R_both pass.** The largest real value seen was 1e9 (a constant `masked_bias`
  buffer in a GPT-NeoX model); the next was about 2.3e3. That leaves about 21 orders of
  magnitude below the 1e30 threshold.
- Other notes: only 3 models had any |x| > 1e3; 2 Pythia models contain NaN or Inf (so a NaN/Inf
  rule would false-flag). After the fact: no BF16 tensor in the sample had a single subnormal;
  all subnormals were in F32.
- Speed: 89 GB in 259 s of scan time on this Mac (about 0.34 GB/s), so about 45 s for a 15 GB
  checkpoint. Too slow for the default scan, fine as an opt-in deep check.
- 0 of 91 bounds the per-model rate below about 3% (rule of three). Models over 3.5 GB not sampled.

## Recommendation

If built: one opt-in rule on R_huge (BF16/F32 weight values with |x| > 1e30), reporting the tensor
names and counts, with subnormal counts as supporting detail, not as a trigger.

Why R_huge and not subnormals: the amplifier is structural to this attack. A subnormal trigger
(below about 1.2e-38) only reaches normal activation scale if something multiplies it by roughly
1e38, so the huge values have to be there. Subnormals alone occur in real fp32 models.

Limits: a variant that spreads the amplification over several layers, uses a different float
trick, or ends up quantized (GGUF Q4/Q5) may not trip it. It also says nothing about backdoors
trained into normal-looking weights. Report it as "values far outside any trained range", not as
"backdoored".
