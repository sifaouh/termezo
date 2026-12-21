"""Fine-tuning entry point: termezo-train, or python -m termezo.main."""
import os

import torch

from termezo.cli import parse_args
from termezo.utils.seed import reset_randomness
# The trainer import sets up logging, so it has to come before the model imports.
from termezo.training.trainer import Trainer
from termezo.models.loading import load_model_and_tokenizer
from termezo.models.heads import cls_head_prepare_model
from termezo.models.freezing import freeze_embeddings, freeze_ternary_layers, freeze_fp_params
from termezo.modes import SPARSE_MODES


def build_save_folder(args):
    folder = args.save_folder + 'results/' + args.training_mode + '/'

    # Local model dirs (e.g. a scripts/gptq_latent.py artifact) are named by their basename.
    model_tag = (os.path.basename(os.path.normpath(args.model_id)) if os.path.isdir(args.model_id)
                 else args.model_id.replace('/', '_'))
    folder += model_tag + '/' + args.task_name + '/' \
        'lr' + str(args.ft_lr) + '_bs' + str(args.ft_batch_size)
    # weight_fraction must be in the path: the trainer re-reads finetuned_model.pth for the
    # test eval, so runs sharing a folder would report each other's weights. Sparse modes only.
    if args.training_mode in SPARSE_MODES and getattr(args, 'weight_fraction', None) is not None:
        folder += '_wf' + str(args.weight_fraction)
        # min-|w| and max-|w| are distinct runs; keep their folders separate.
        if args.training_mode == 'SMeZO':
            folder += '_' + str(getattr(args, 'smezo_selection', 'min'))
            # The seed draws the random mask: different seeds are different masks.
            if getattr(args, 'smezo_selection', 'min') == 'random':
                folder += '_seed' + str(args.seed)
        # Shrinking and fixed active sets are distinct runs.
        if args.training_mode == 'TerMeZO' and getattr(args, 'shrink_active_set', False):
            folder += '_shrink'
    # Ablations: FP-only (ternary frozen, no gammas; QZO has its own folder) and ternary-only.
    if args.training_mode == 'TerMeZO' and args.freeze_ternary_weights:
        folder += '_fponly'
    if args.freeze_fp_params:
        folder += '_ternonly'
    return folder + '/'


def _compile(model):
    import torch._dynamo
    torch._dynamo.config.suppress_errors = True
    model = torch.compile(model, mode='default')
    print("torch.compile enabled (reduce-overhead)")
    return model


def main():
    args = parse_args()
    reset_randomness(args.seed)
    args.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    os.makedirs(args.save_folder, exist_ok=True)
    for key, value in vars(args).items():
        print(f"{key}: {value}")

    if args.last_layer_warmup or args.freeze_embed or args.bp_for_last_layer:
        args.untie_lm_head = True
    if args.ternary_epsilon is None:
        args.ternary_epsilon = args.epsilon

    model, tokenizer, model_config = load_model_and_tokenizer(args)

    if getattr(args, 'torch_compile', False):
        model = _compile(model)

    args.save_folder = build_save_folder(args)
    os.makedirs(args.save_folder, exist_ok=True)
    ckpt_folder = (os.path.join(args.ckpt_dir, os.path.abspath(args.save_folder).lstrip('/'))
                   if args.ckpt_dir else args.save_folder)
    os.makedirs(ckpt_folder, exist_ok=True)
    args.best_ckpt_path = os.path.join(ckpt_folder, "finetuned_model.pth")
    print(f"best checkpoint path: {args.best_ckpt_path}")

    if args.classifier_head:
        model = cls_head_prepare_model(args, model)
    if args.freeze_embed:
        freeze_embeddings(model)
    if args.no_ternary:
        freeze_ternary_layers(model)
    if args.freeze_fp_params:
        freeze_fp_params(model)

    print("Model device:", next(model.parameters()).device)
    print("Model dtype:", next(model.parameters()).dtype)
    print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
    trainer = Trainer(model, tokenizer, args, is_interactive=args.is_interactive)
    if getattr(args, 'eval_baseline_only', False):
        # Eval the untrained model and exit.
        trainer.evaluate_baseline()
    else:
        trainer.train()


if __name__ == "__main__":
    main()
