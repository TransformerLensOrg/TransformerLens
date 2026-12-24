#!/usr/bin/env python3
"""Generate a markdown report of supported and unsupported models.

This script generates a comprehensive report showing:
- All supported model IDs grouped by architecture
- Total count of supported models
- Unsupported architectures with model counts and descriptions

Usage:
    python -m transformer_lens.tools.model_registry.generate_report
    python -m transformer_lens.tools.model_registry.generate_report --output custom_report.md
    python -m transformer_lens.tools.model_registry.generate_report --help
"""

import argparse
from datetime import datetime
from pathlib import Path

from .api import (
    get_registry_stats,
    get_supported_architectures,
    get_supported_models,
    get_unsupported_architectures,
)

# Descriptions of common architectures (both supported and unsupported)
ARCHITECTURE_DESCRIPTIONS: dict[str, str] = {
    # Supported architectures
    "AfmoeForCausalLM": "Arcee AI's Trinity MoE with sandwich norms, gated attention, and token-choice routing",
    "ArceeForCausalLM": "Arcee AI's AFM, a Llama-style decoder with an ungated squared-ReLU (ReLU^2) MLP",
    "ASTForAudioClassification": "MIT's Audio Spectrogram Transformer model for audio classification",
    "GPT2LMHeadModel": "OpenAI's GPT-2 decoder-only transformer for causal language modeling",
    "GPTNeoForCausalLM": "EleutherAI's GPT-Neo, an open-source GPT-3-like model",
    "GPTNeoXForCausalLM": "EleutherAI's GPT-NeoX architecture used in Pythia models",
    "GPTJForCausalLM": "EleutherAI's GPT-J 6B parameter model",
    "LlamaForCausalLM": "Meta's LLaMA architecture, basis for many open models",
    "Llama4ForCausalLM": "Meta's Llama 4 text decoder with interleaved MoE and NoPE layers",
    "Llama4ForConditionalGeneration": "Meta's Llama 4 Scout/Maverick vision-language model",
    "LongT5ForConditionalGeneration": "Google's LongT5 with local or transient-global encoder attention",
    "LEDForConditionalGeneration": "AllenAI's Longformer Encoder-Decoder for long documents",
    "Florence2ForConditionalGeneration": "Microsoft's Florence-2 vision-language model with DaViT backbone and BART text stack",
    "Lfm2ForCausalLM": "LiquidAI's LFM2 hybrid convolution/attention dense model",
    "LLaDAModelLM": "GSAI's bidirectional masked-diffusion language model (single-forward support)",
    "Lfm2MoeForCausalLM": "LiquidAI's LFM2 hybrid convolution/attention Mixture of Experts model",
    "Lfm3ForCausalLM": "LiquidAI's LFM3 hybrid convolution/sliding/full attention model with sandwich norms and gated attention heads",
    "MistralForCausalLM": "Mistral AI's efficient 7B parameter model with sliding window attention",
    "Mistral3ForConditionalGeneration": "Mistral AI's Mistral-Small VLM (Pixtral tower + Mistral decoder)",
    "MixtralForCausalLM": "Mistral AI's Mixture of Experts model",
    "MuseGlimmerForConditionalGeneration": "Meta's Muse Glimmer VLM (gated QK-norm attention, interleaved NoPE layers)",
    "GemmaForCausalLM": "Google's Gemma lightweight open model family",
    "Gemma2ForCausalLM": "Google's Gemma 2 with improved architecture",
    "Gemma3ForCausalLM": "Google's Gemma 3 latest generation",
    "Gemma3nForConditionalGeneration": "Google's Gemma 3n efficient tri-modal model (text-only support)",
    "Gemma4ForConditionalGeneration": "Google's Gemma 4 multimodal model family (text-only support)",
    "Gemma4UnifiedForConditionalGeneration": "Google's Gemma 4 unified encoder-free multimodal model (text-only support)",
    "Gemma4ForCausalLM": "Google's Gemma 4 bare text decoder",
    "DeepseekV4ForCausalLM": "DeepSeek V4 with mHC residual streams and hybrid compressed attention",
    "GlmMoeDsaForCausalLM": "Z.ai's GLM-5 MoE model with DeepSeek Sparse Attention",
    "Glm4MoeForCausalLM": "Z.ai's GLM-4.5/4.6/4.7 sparse Mixture-of-Experts causal LM",
    "Glm4MoeLiteForCausalLM": "Z.ai's GLM-4.7-Flash MoE with DeepSeek-style latent attention",
    "Qwen2ForCausalLM": "Alibaba's Qwen2 multilingual model",
    "Qwen2MoeForCausalLM": "Alibaba's Qwen2 sparse Mixture-of-Experts model with shared experts",
    "Qwen2_5_VLForConditionalGeneration": "Alibaba's Qwen2.5-VL vision-language model (windowed ViT + mRoPE decoder)",
    "Qwen3VLForConditionalGeneration": "Alibaba's Qwen3-VL with DeepStack multi-level visual injection",
    "Qwen3VLMoeForConditionalGeneration": "Alibaba's Qwen3-VL-MoE (DeepStack + sparse expert routing)",
    "Qwen3ForCausalLM": "Alibaba's Qwen3 latest generation",
    "Qwen3_5ForConditionalGeneration": "Alibaba's Qwen3.5 vision-language model",
    "Qwen3_5MoeForCausalLM": "Alibaba's Qwen3.5-MoE hybrid linear-attention sparse-MoE text model",
    "Qwen3_5MoeForConditionalGeneration": "Alibaba's Qwen3.5-MoE vision-language model",
    "BloomForCausalLM": "BigScience's BLOOM multilingual model",
    "OPTForCausalLM": "Meta's Open Pre-trained Transformer",
    "PhiForCausalLM": "Microsoft's Phi small language model",
    "Phi3ForCausalLM": "Microsoft's Phi-3 improved small model",
    "PhiMoEForCausalLM": "Microsoft's Phi sparse Mixture of Experts model",
    "FalconForCausalLM": "TII's Falcon model series",
    "FalconH1ForCausalLM": "TII's Falcon-H1 parallel attention + Mamba-2 hybrid series",
    "JambaForCausalLM": "AI21's Jamba interleaved attention + Mamba-1 hybrid with optional MoE",
    "OlmoForCausalLM": "Allen AI's OLMo open language model",
    "Olmo2ForCausalLM": "Allen AI's OLMo 2 with improved training",
    "Olmo3ForCausalLM": "Allen AI's OLMo 3 latest generation",
    "OlmoeForCausalLM": "Allen AI's OLMoE Mixture of Experts model",
    "OlmoHybridForCausalLM": "Allen AI's OLMo Hybrid (GatedDeltaNet linear attention + full attention)",
    "StableLmForCausalLM": "Stability AI's StableLM model",
    "SmolLM3ForCausalLM": "Hugging Face's SmolLM3 compact open model with NoPE layers",
    "T5ForConditionalGeneration": "Google's T5 encoder-decoder model (partial support)",
    "T5WithLMHeadModel": "Legacy T5 class name on old google-t5 checkpoints (t5-3b, t5-11b)",
    "T5GemmaForConditionalGeneration": "Google's T5Gemma encoder-decoder model with Gemma-style RoPE, GQA, and gated MLP",
    "BambaForCausalLM": "IBM's Bamba hybrid Mamba-2 + attention decoder",
    "BartForConditionalGeneration": "Facebook's BART encoder-decoder model",
    "M2M100ForConditionalGeneration": "Meta's M2M100 / NLLB-200 multilingual translation encoder-decoder",
    "MarianMTModel": "Helsinki-NLP's Marian opus-mt translation encoder-decoder",
    "OpenAIGPTLMHeadModel": "The original OpenAI GPT-1 decoder (post-norm, no final LN)",
    "SeedOssForCausalLM": "ByteDance's Seed-OSS Llama-layout decoder with config-gated biases",
    "NemotronForCausalLM": "NVIDIA's dense Nemotron/Minitron decoder (LayerNorm1P, squared-ReLU MLP)",
    "BloomModel": "Headless Bloom checkpoints (loads as BloomForCausalLM with tied embeddings)",
    "BertLMHeadModel": "BERT with a causal LM head (decoder-style BERT; same module tree as BertForMaskedLM)",
    "RobertaForMaskedLM": "RoBERTa with masked language modeling head",
    "Idefics3ForConditionalGeneration": "HuggingFace's Idefics3/SmolVLM vision-language model (granite-docling)",
    "Qwen2AudioForConditionalGeneration": "Alibaba's Qwen2-Audio (Whisper-style encoder + Qwen2 decoder)",
    "Ernie4_5ForCausalLM": "Baidu's dense ERNIE 4.5 Llama-layout decoder",
    "Ernie4_5_MoeForCausalLM": "Baidu's ERNIE 4.5 MoE (shared experts, dense prefix, interleaved RoPE)",
    "GlmForCausalLM": "Z.ai's dense GLM-4 decoder (interleaved partial RoPE, joint gate_up MLP)",
    "Glm4ForCausalLM": "Z.ai's GLM-4-0414 / GLM-Z1 decoder with sandwich norms",
    "Glm4vForConditionalGeneration": "Z.ai's GLM-4V / GLM-4.1V reasoning vision-language model",
    "GlmAsrForConditionalGeneration": "Z.ai's GLM-ASR speech recognizer (audio encoder + Llama decoder)",
    "Starcoder2ForCausalLM": "BigCode's StarCoder2 code model (LayerNorm, biased projections)",
    "BitNetForCausalLM": "Microsoft's BitNet b1.58 (llama layout with attn/ffn sub-layer norms)",
    "Exaone4ForCausalLM": "LG AI Research's EXAONE 4.0 (post-norms in residual, per-head QK-norm, hybrid sliding attention)",
    "BlenderbotForConditionalGeneration": "Meta's Blenderbot dialogue encoder-decoder (asymmetric stacks)",
    "MiniMaxM2ForCausalLM": "MiniMax's M2 sparse-MoE decoder with sigmoid routing",
    "MiniCPMForCausalLM": "OpenBMB's dense MiniCPM decoder with muP embedding/residual/logit scaling (remote code)",
    "MiniCPM3ForCausalLM": "OpenBMB's MiniCPM3: DeepSeek-V2 Multi-head Latent Attention with MiniCPM muP scaling, all layers dense",
    "ExaoneForCausalLM": "LG AI Research's EXAONE-3.x Korean-English decoder (remote code)",
    "FalconMambaForCausalLM": "TII's FalconMamba pure-SSM decoder (Mamba-1 with B/C/dt RMS)",
    "T5Gemma2ForConditionalGeneration": "Google's T5Gemma2 multimodal encoder-decoder model with merged self+cross decoder attention, QK-norm, and dual RoPE (text-only bridge support)",
    "HrmTextForCausalLM": "Sapient Intelligence's HRM-Text hierarchical two-timescale recurrent model",
    "BD3LM": "Kuleshov Group's Block Diffusion Language Model (ICLR 2025) for masked text generation",
    "DreamModel": "HKU-NLP's Dream 7B discrete-diffusion LM (Qwen2.5-based, bidirectional; also Apple DiffuCoder)",
    "AudioFlamingo3ForConditionalGeneration": "NVIDIA Audio Flamingo 3 audio LALM (Whisper tower + Qwen2.5 LM)",
    "Emu3ForConditionalGeneration": "BAAI Emu3 unified next-token text+image generation (VQ tokens in a shared vocab)",
    "FlexOlmoForCausalLM": "AllenAI FlexOlmo federated MoE (merged OLMo-2 experts, inference-time data opt-out)",
    "MusicFlamingoForConditionalGeneration": "NVIDIA Music Flamingo / Audio Flamingo Next (AF3 + temporal rotary conditioning)",
    "GiddForDiffusionLM": "GIDD uniform-noise diffusion LM with self-correction (only open non-masked dLM at scale)",
    "HyenaDNAForCausalLM": "HazyResearch HyenaDNA genomic LM (attention-free Hyena long-conv operator)",
    "LLaDA2MoeModelLM": "Ant Group LLaDA 2.x masked block-diffusion LM on a DeepSeek-V3-style MoE decoder",
    "JetMoeForCausalLM": "MIT-IBM JetMoE, the only open at-scale Mixture-of-Attention-heads model",
    "LagunaForCausalLM": "poolside Laguna coding MoE (heterogeneous per-layer head counts, softplus attention gating)",
    "ModernBertDecoderForCausalLM": "JHU Ettin decoders (ModernBERT recipe run causally; paired encoder/decoder science suite)",
    "Jais2ForCausalLM": "G42/Inception Jais 2 Arabic-English family (Nemotron-shaped LN decoder)",
    "Ministral3ForCausalLM": "Mistral AI Ministral 3 edge models (pure Mistral shape)",
    "VaultGemmaForCausalLM": "Google VaultGemma, the only fully DP-SGD-pretrained open LLM (Gemma 2 minus post-norms)",
    "YoutuForCausalLM": "Tencent Youtu-LLM: laptop-scale dense Multi-head Latent Attention (DeepSeek-V2 MLA, all layers dense)",
    "SwitchTransformersForConditionalGeneration": "Google Switch Transformer, the foundational top-1 capacity-routed MoE (encoder-decoder)",
    "RwkvForCausalLM": "BlinkDL RWKV-4 WKV linear-attention RNN (Pythia-parallel Pile suite)",
    "NanoChatForCausalLM": "Karpathy's nanochat education-stack decoder (weightless norms, relu^2 MLP, capped logits)",
    "HunYuanDenseV1ForCausalLM": "Tencent's open source decoder models",
    "ViTModel": "Vision Transformer (bare encoder, no classification head)",
    "ViTForImageClassification": "Vision Transformer with an image classification head",
    "DeiTModel": "Data-efficient Image Transformer (bare encoder)",
    "DeiTForImageClassification": "DeiT with a single CLS-token classification head",
    "DeiTForImageClassificationWithTeacher": "Distilled DeiT: CLS-token and distillation-token heads, averaged",
    "Dinov2Model": "Meta's self-supervised DINOv2 vision Transformer (bare encoder)",
    "Dinov2WithRegistersModel": "DINOv2 with register tokens (bare encoder)",
    "SiglipVisionModel": "Google's SigLIP vision tower (bare encoder, attention-pooling head)",
    "SiglipForImageClassification": "SigLIP vision tower with a mean-pooled image classification head",
    "Wav2Vec2Model": "Facebook's Wav2Vec 2.0 for speech",
    "HubertModel": "Facebook's HuBERT for speech",
    "WhisperForConditionalGeneration": "OpenAI's Whisper speech recognition encoder-decoder (log-mel audio encoder, text decoder)",
    "Cohere2ForCausalLM": "Cohere's Command-A architecture with interleaved sliding-window RoPE and full-attention NoPE layers",
    "OuroForCausalLM": "ByteDance's Ouro looped language model (LoopLM) with weight-shared iterated depth",
    "RavenForCausalLM": "tomg-group-umd's Huginn depth-recurrent decoder (prelude / weight-tied recurrent core / coda) with runtime recurrence count",
    "RWKV7ForCausalLM": 'fla-hub\'s RWKV-7 ("Goose") attention-free recurrent decoder with generalized-delta-rule time-mixing and squared-ReLU channel-mixing',
    # Unsupported architectures
    "BertModel": "Google's BERT bidirectional encoder for understanding tasks",
    "BertForMaskedLM": "BERT with masked language modeling head",
    "BertForSequenceClassification": "BERT fine-tuned for classification",
    "RobertaModel": "Facebook's RoBERTa, optimized BERT training",
    "DistilBertModel": "Distilled version of BERT, 40% smaller",
    "AlbertModel": "A Lite BERT with parameter sharing",
    "XLNetLMHeadModel": "Google/CMU's XLNet with permutation language modeling",
    "ElectraModel": "Google's ELECTRA with replaced token detection",
    "DebertaModel": "Microsoft's DeBERTa with disentangled attention",
    "DebertaV2Model": "DeBERTa version 2 with improved architecture",
    "MPNetModel": "Microsoft's MPNet combining MLM and PLM",
    "LongformerModel": "Allen AI's Longformer for long documents",
    "BigBirdModel": "Google's BigBird with sparse attention",
    "ReformerModel": "Google's Reformer with locality-sensitive hashing",
    "MBartForConditionalGeneration": "Multilingual BART",
    "PegasusForConditionalGeneration": "Google's PEGASUS for summarization",
    "MT5ForConditionalGeneration": "Multilingual T5",
    "WhisperForConditionalGeneration": "OpenAI's Whisper speech recognition",
    "CLIPModel": "OpenAI's CLIP vision-language model",
    "SwinModel": "Microsoft's Swin Transformer for vision",
    "BeitModel": "Microsoft's BERT pre-training for images",
    "BeitForImageClassification": "Microsoft BEiT and DiT with an image classification head",
    "ConvNextModel": "Facebook's ConvNeXt modernized ConvNet",
    "SegformerModel": "NVIDIA's SegFormer for segmentation",
    "SpeechT5Model": "Microsoft's SpeechT5 for speech tasks",
    "BlipModel": "Salesforce's BLIP vision-language model",
    "Blip2Model": "Salesforce's BLIP-2 with frozen LLM",
    "LlavaForConditionalGeneration": "Visual instruction-tuned LLaMA",
    "GitModel": "Microsoft's GIT for vision-language",
    "PaliGemmaForConditionalGeneration": "Google's PaliGemma vision-language",
    "CohereForCausalLM": "Cohere's Command models",
    "DeepseekForCausalLM": "DeepSeek's open models",
    "InternLMForCausalLM": "Shanghai AI Lab's InternLM",
    "BaichuanForCausalLM": "Baichuan's Chinese-focused models",
    "YiForCausalLM": "01.AI's Yi model series",
    "OrionForCausalLM": "OrionStar's Orion models",
    "StarcoderForCausalLM": "BigCode's StarCoder for code",
    "CodeLlamaForCausalLM": "Meta's Code Llama for programming",
    "CodeGenForCausalLM": "Salesforce's CodeGen models",
    "SantacoderForCausalLM": "BigCode's SantaCoder",
}


def get_architecture_description(arch_id: str) -> str:
    """Get a description for an architecture, with fallback."""
    if arch_id in ARCHITECTURE_DESCRIPTIONS:
        return ARCHITECTURE_DESCRIPTIONS[arch_id]

    # Generate a basic description from the name
    if "ForCausalLM" in arch_id:
        base = arch_id.replace("ForCausalLM", "")
        return f"{base} architecture for causal language modeling"
    elif "ForConditionalGeneration" in arch_id:
        base = arch_id.replace("ForConditionalGeneration", "")
        return f"{base} encoder-decoder for conditional generation"
    elif "ForMaskedLM" in arch_id:
        base = arch_id.replace("ForMaskedLM", "")
        return f"{base} with masked language modeling head"
    elif "ForSequenceClassification" in arch_id:
        base = arch_id.replace("ForSequenceClassification", "")
        return f"{base} fine-tuned for sequence classification"
    elif "Model" in arch_id:
        base = arch_id.replace("Model", "")
        return f"{base} base model architecture"
    else:
        return "Transformer architecture"


def generate_report(output_path: Path | None = None) -> str:
    """Generate the markdown report.

    Args:
        output_path: Optional path to write the report. If None, only returns the string.

    Returns:
        The generated markdown report as a string.
    """
    # Gather data
    models = get_supported_models()
    architectures = get_supported_architectures()
    gaps = get_unsupported_architectures()
    stats = get_registry_stats()

    # Group models by architecture
    models_by_arch: dict[str, list[str]] = {}
    for model in models:
        arch = model.architecture_id
        if arch not in models_by_arch:
            models_by_arch[arch] = []
        models_by_arch[arch].append(model.model_id)

    # Sort models within each architecture
    for arch in models_by_arch:
        models_by_arch[arch].sort()

    # Calculate totals
    total_supported = len(models)
    total_unsupported = sum(g.total_models for g in gaps)
    total_all = total_supported + total_unsupported

    # Build report
    lines = []
    lines.append("# TransformerLens Model Compatibility Report")
    lines.append("")
    lines.append(f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
    lines.append("")

    # Summary
    lines.append("## Summary")
    lines.append("")
    lines.append(f"| Metric | Count |")
    lines.append(f"|--------|-------|")
    lines.append(f"| Supported Models | {total_supported:,} |")
    lines.append(f"| Supported Architectures | {len(architectures)} |")
    lines.append(f"| Verified Models | {stats['total_verified']} |")
    lines.append(f"| Provisional Models | {stats.get('total_provisional', 0)} |")
    lines.append(f"| Unsupported Architectures | {len(gaps)} |")
    lines.append(f"| Models in Unsupported Architectures | {total_unsupported:,} |")
    lines.append(f"| **Total Potential Models** | **{total_all:,}** |")
    lines.append("")

    # Supported models section
    lines.append("## Supported Models")
    lines.append("")
    lines.append(
        f"TransformerLens supports **{total_supported:,} models** across **{len(architectures)} architectures**."
    )
    lines.append("")

    for arch in sorted(models_by_arch.keys()):
        model_list = models_by_arch[arch]
        desc = get_architecture_description(arch)
        lines.append(f"### {arch}")
        lines.append("")
        lines.append(f"*{desc}*")
        lines.append("")
        lines.append(f"**{len(model_list)} models:**")
        lines.append("")
        for model_id in model_list:
            model_entry = next((m for m in models if m.model_id == model_id), None)
            if model_entry and model_entry.status == 1:
                badge = " ✓"
            elif model_entry and model_entry.status == 4:
                badge = " ⚠"
            else:
                badge = ""
            lines.append(f"- `{model_id}`{badge}")
        lines.append("")

    # Unsupported architectures section
    lines.append("## Unsupported Architectures")
    lines.append("")
    lines.append(
        f"The following **{len(gaps)} architectures** are not yet supported by TransformerLens,"
    )
    lines.append(f"representing **{total_unsupported:,} models** on HuggingFace.")
    lines.append("")
    lines.append("| Architecture | Models | Description |")
    lines.append("|--------------|--------|-------------|")

    for gap in gaps:
        desc = get_architecture_description(gap.architecture_id)
        lines.append(f"| `{gap.architecture_id}` | {gap.total_models:,} | {desc} |")

    lines.append("")

    # Footer
    lines.append("---")
    lines.append("")
    lines.append(
        "*Report generated by `python -m transformer_lens.tools.model_registry.generate_report`*"
    )
    lines.append("")
    lines.append("✓ = Verified to work with TransformerLens")
    lines.append(
        "⚠ = Provisional (structural check only; not numerically verified against HuggingFace)"
    )

    report = "\n".join(lines)

    # Write to file if path provided
    if output_path:
        output_path.write_text(report)
        print(f"Report written to: {output_path}")

    return report


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Generate a markdown report of TransformerLens model compatibility.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Generate report to default location (MODEL_COMPATIBILITY_REPORT.md)
    python -m transformer_lens.tools.model_registry.generate_report

    # Generate report to custom location
    python -m transformer_lens.tools.model_registry.generate_report -o my_report.md

    # Print report to stdout only
    python -m transformer_lens.tools.model_registry.generate_report --stdout
""",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output file path (default: MODEL_COMPATIBILITY_REPORT.md in current directory)",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Print report to stdout instead of writing to file",
    )

    args = parser.parse_args()

    if args.stdout:
        report = generate_report()
        print(report)
    else:
        output_path = args.output or Path("MODEL_COMPATIBILITY_REPORT.md")
        generate_report(output_path)


if __name__ == "__main__":
    main()
