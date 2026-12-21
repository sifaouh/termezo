# TerMeZO: Ternary Sparse Zeroth-Order Optimization for Fine-tuning BitNet Models at the Edge

The official implementation for ICLR 2027 paper "TerMeZO: Ternary Sparse Zeroth-Order
Optimization for Fine-tuning BitNet Models at the Edge".

[[OpenReview](https://openreview.net/forum?id=bstvvfFV4y)] [[arXiv](https://arxiv.org/abs/2609.33548)]

TerMeZO is a sparse MeZO scheme for fine-tuning BitNet models (ternary weights). The sparse mask comes from the geometry of the ternary quantizer itself: in the ternary layers, only the latent weights closest to a quantization boundary, the ones a small
perturbation can actually flip, are perturbed and updated. Building the mask needs no gradients,
no extra data and no extra memory. On BitNet models from 1B to 3B parameters (classification, instruction following, math reasoning), TerMeZO matches or exceeds full-parameter MeZO with a
smaller fine-tuning memory footprint.

## Installation

Python 3.11, CUDA 12.6.

```bash
conda create -n mezo_env python=3.11 -y
conda activate mezo_env
pip install -r requirements.txt
```

## Training modes

`--training_mode` selects the scheme:

| Mode | Scheme |
| --- | --- |
| `TerMeZO` | terMeZO: sparse ZO with quantization-boundary-aware selection |
| `BP` | Backpropagation |
| `MeZO` | Full-parameter MeZO |
| `QZO` | ZO with frozen ternary weights and tuned scales |
| `FIMMeZO` | Fisher-information-based sparse MeZO |
| `SMeZO` | Sparse MeZO: top-k via weight magnitude (`--smezo_selection min\|max`), or a uniformly random mask (`random`, drawn from `--seed`) |
| `QuZO` | Latent-free ZO on the ternary weights with stochastic rounding |
| `QALoRAMeZO` | QALoRA-style adapters trained with ZO |


### Example: TerMeZO on GSM8K with Falcon-E-3B

```bash
termezo-train \
    --config configs/falcon_e_instruct_termezo.yaml \
    --model_id tiiuae/Falcon-E-3B-Base \
    --task_name GSM8K \
    --training_mode TerMeZO \
    --ft_lr 5e-5 \
    --ft_batch_size 16 \
    --ft_epochs 30 \
    --num_perturb 5 \
    --perturbation_type Gaussian \
    --epsilon 1e-3 \
    --save_model \
    --save_folder ./checkpoints/terMeZO_instruct/ 
```

Flags given on the command line override the config.

## Launchers

| Script | Covers |
| --- | --- |
| `terMeZO_instruct_tmux.sh` | Instruction tasks (GSM8K, Magicoder, …): MeZOFull, TerMeZO, QZO, QALoRA, FIM, QuZO, SMeZOmin/max/random, FPOnly / TernaryOnly ablations |
| `BP_instruct_tmux.sh` | BP baselines on the instruction tasks |
| `terMeZO_bitnet_ms.sh` | GLUE (BitNet-2B): MeZOFull, TerMeZO, QZO, QALoRA, FIM, SMeZOmin/max/random |
| `terMeZO_falcon_e.sh` | GLUE (Falcon-E): MeZOFull, TerMeZO, QZO |
| `bp_bitnet_ms.sh` | BP on GLUE (BitNet-2B) |
| `bp_falcon_e.sh` | BP on GLUE (Falcon-E) |

Examples:

```bash
TASKS=RTE RUN_TYPES="MeZOFull TerMeZO" ALLOWED_GPUS="0 1" ./scripts/terMeZO_bitnet_ms.sh

TASKS=GSM8K RUN_TYPES=TerMeZO MODEL_IDS="tiiuae/Falcon-E-3B-Base" LRS=5e-5 EPOCHS=30 ALLOWED_GPUS="0" ./scripts/terMeZO_instruct_tmux.sh
```

## Citation

```bibtex
@misc{sifaou2026termezoternarysparsezerothorder,
      title={TerMeZO: Ternary Sparse Zeroth-Order Optimization for Fine-tuning BitNet Models at the Edge},
      author={Houssem Sifaou and Prabodh Katti and Bipin Rajendran and Osvaldo Simeone},
      year={2026},
      eprint={2609.33548},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2609.33548},
}
```
