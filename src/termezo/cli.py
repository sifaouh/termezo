"""Command-line flags; a --config YAML fills in the defaults."""
import argparse

import yaml


def _load_config(path):
    """Load a YAML config as a flat dict, dropping nulls.

    Keys must be argparse dest names (e.g. `model_id`), not flag names.
    """
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return {k: v for k, v in cfg.items() if v is not None}


def parse_args():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config', type=str, default=None)
    pre_args, remaining = pre.parse_known_args()

    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--config',              type=str,       default=None,       help='path to YAML config file; CLI flags override config values')
    parser.add_argument('--seed',                type=int,       default=0,          help='')
    parser.add_argument('--eval_interval',       type=int,       default=100,        help='eval every N steps')
    parser.add_argument('--ft_batch_size',       type=int,       default=16,         help='batch size for fine-tuning')
    parser.add_argument('--gen_batch_size',      type=int,       default=16,         help='batch size for generation-task eval (F1) decoding')
    parser.add_argument('--grad_accum_steps',    type=int,       default=1,          help='number of steps to accumulate gradients for before updating model weights')
    parser.add_argument('--ft_lr',               type=float,     default=3e-4,       help='learning rate for fine-tuning')

    parser.add_argument('--ft_epochs',           type=int,       default=10,         help='number of epochs for fine-tuning; ignored (overridden) if --max_steps is set')
    parser.add_argument('--max_steps',           type=int,       default=0,          help='if >0, train for exactly this many steps instead of --ft_epochs (MeZO protocol default: 20000, e.g. via mezo.sh)')
    parser.add_argument('--num_perturb',         type=int,       default=5,          help='number of perturbations for MeZO')
    parser.add_argument('--epsilon',             type=float,     default=1e-3,       help='epsilon for MeZO')
    parser.add_argument('--optimizer',           type=str,       default='sgd',      help='optimizer type for BP: sgd, adamw, adafactor (factored, no momentum: fits 8B BP-STE on one GPU)')
    parser.add_argument('--gradient_checkpointing', action='store_true',         help='BP only: recompute activations in backward (needed for 8B BP-STE on one GPU)')
    parser.add_argument('--log_flip_stats',      action='store_true',            help='ZO only, logging: at each eval print the mean probe flip probability of all quantized latents and of the P∪Q set (stale-mask diagnostic)')


    parser.add_argument('--training_mode',       type=str,      default="BP",        help='BP; MeZO; TerMeZO; QZO; QALoRAMeZO; FIMMeZO; SMeZO; QuZO')
    parser.add_argument('--task_name',           type=str,      default="SST2",      help='SST2, RTE, etc.')
    parser.add_argument('--num_train',           type=int,      default=1000,        help='number of training samples to draw (MeZO large-model protocol default: 1000)')
    parser.add_argument('--num_dev',             type=int,      default=500,         help='number of dev samples carved from the tail of the sampled training set; used for periodic monitoring/best-checkpoint selection, not the reported metric (MeZO default: 500; 100 for CB/Copa, which have <1500 train examples)')
    parser.add_argument('--num_eval',            type=int,      default=1000,        help='number of held-out samples drawn from the validation split; reported as the final test metric (MeZO default: 1000)')
    parser.add_argument('--train_set_seed',      type=int,      default=None,        help='seed for sampling train/dev/test subsets; defaults to --seed if unset')
    parser.add_argument('--save_folder',         type=str,      default='./',        help='folder to save model checkpoints')
    parser.add_argument('--max_len',             type=int,      default=256,         help='maximum sequence length for fine-tuning glue tasks')

    parser.add_argument('--weight_precision',    type=str,      default='float32',          help='precision for model weights')
    parser.add_argument('--zo_latent_precision', type=str,      default=None,               help='ablation only: override the float32 latent-weight floor that ZO modes normally force, e.g. float16. Also sets the autocast dtype for ZO forward passes, so the whole pipeline runs at this precision. Leave unset for real runs')
    parser.add_argument('--torch_compile',       action='store_true',                       help='wrap model with torch.compile(reduce-overhead) for faster forward passes')
    parser.add_argument('--perturbation_type',   type=str,      default='Rademacher',       help='type of perturbation for MeZO')
    parser.add_argument('--weight_decay',        type=float,    default=0.0,                help='weight decay')
    parser.add_argument('--tune_gammas',         action='store_true',                       help='whether to tune the γ scales for ternary layers')

    parser.add_argument('--model_id',            type=str,                    default='roberta-large',  help='the model id: e.g. roberta-large, microsoft/bitnet-b1.58-2B-4T-bf16')
    parser.add_argument('--save_model',          dest='save_model',           action='store_true',      help='whether to save the model during fine-tuning')
    parser.add_argument('--last_layer_warmup',   dest='last_layer_warmup',    action='store_true',      help='whether to do BP last layer warmup before MeZO')
    parser.add_argument('--warmup_steps',        type=int,      default=1000,                           help='number of steps for last layer BP warmup')
    parser.add_argument('--warmup_frac',         type=float,    default=0.01,                           help='fraction of total training steps for last layer BP warmup (overrides --warmup_steps if larger)')
    parser.add_argument('--warmup_lr',           type=float,    default=1e-3,                           help='learning rate for last layer BP warmup')

    parser.add_argument('--bp_for_last_layer',      dest='bp_for_last_layer',       action='store_true', help='whether to continue BP on the last layer during MeZO training instead of just warmup')
    parser.add_argument('--bp_last_layer_autograd', dest='bp_last_layer_autograd',  action='store_true', help='use full PyTorch autograd (loss.backward) for last-layer BP step instead of the memory-efficient manual/analytic gradient')
    parser.add_argument('--last_layer_lr',          type=float,                     default=1e-3,        help='learning rate for last layer BP/ZO during MeZO training')

    parser.add_argument('--classifier_head',        action='store_true',            help='use classifier head')
    parser.add_argument('--freeze_embed',           action='store_true',            help='freeze embedding layer during fine-tuning')
    parser.add_argument('--num_labels',             type=int,  default=2,           help='number of classification labels')
    parser.add_argument('--untie_lm_head',          action='store_true',            help='whether to untie lm_head weights from embedding weights (if applicable)')
    parser.add_argument('--lr_scheduler_type',      type=str,  default='linear',    help='learning rate scheduler type: linear, cosine, constant')
    parser.add_argument('--min_lr',                 type=float, default=None,       help='BP only: floor for the cosine schedule (uses get_cosine_with_min_lr_schedule_with_warmup, like test_ternary). If set, overrides the plain cosine decay-to-0.')
    parser.add_argument('--warmup_ratio',           type=float, default=None,       help='BP only: fraction of total optimizer steps used for linear warmup before cosine decay (test_ternary default 0.03). Only used when --min_lr is set.')
    parser.add_argument('--is_interactive',         action='store_true',            help='use interactive mode')
    parser.add_argument('--sparse_bp',              action='store_true',            help='restrict BP gradient to P∪Q boundary weights only (STE + ternary selection); mirrors TerMeZO selection in BP mode')
    parser.add_argument('--ternary_update_freq',    type=int,   default=10,         help='update ternary weights every N steps (1 = every step); also controls sparse-BP ternary update cadence')
    parser.add_argument('--freeze_ternary_weights', action='store_true',            help='never update ternary latent weights — only optimize γ scales and FP params (QZO mode)')
    parser.add_argument('--ternary_epsilon',        type=float, default=1e-2,       help='epsilon for ternary weight/gamma perturbations; defaults to --epsilon if not set')
    parser.add_argument('--weight_fraction',  type=float, default=None,       help='target fraction of ternary weights in P/Q sets; overrides --ternary_epsilon adaptively')
    parser.add_argument('--shrink_active_set',      action='store_true',            help='TerMeZO only: let the P∪Q active set shrink over training, S_t = {i in S_(t-1) : d_i(w_t) <= xi_0}, with xi_0 the initial rho_0-quantile of boundary distances (weights that drift out of the band are frozen for good). Off (default) = pure terMeZO with the fixed initial set')
    parser.add_argument('--gamma_update_freq',      type=int,   default=1,          help='update ternary layer gamma (scale) every N steps (1 = every step)')
    parser.add_argument('--no_ternary',             action='store_true',            default=False, help='skip BitNet layer replacement; keep all layers as standard nn.Linear (no STE ternary quantisation). Drives the BP-NonTernaryOnly arm in scripts/bp_{bitnet_ms,falcon_e}.sh')
    parser.add_argument('--freeze_fp_params',       action='store_true',            default=False, help='ternary-only ablation: freeze every full-precision param (embeddings, lm_head, norms) so ZO updates only the selected ternary latents. The FP-only counterpart is --training_mode TerMeZO --freeze_ternary_weights')
    parser.add_argument('--fisher_warmup_steps',    type=int,   default=100,        help='FIMMeZO: number of backward passes over the WikiText corpus used to accumulate Fisher information (Σ grad²) for the sparse mask')
    parser.add_argument('--fisher_block_size',      type=int,   default=512,        help='FIMMeZO: token block length per WikiText sequence used during Fisher calibration')
    parser.add_argument('--fisher_batch_size',      type=int,   default=8,          help='FIMMeZO: batch size for the WikiText Fisher-calibration backward passes')
    parser.add_argument('--quzo_ternary_epsilon',   type=float, default=None,       help='QuZO: probe size for the stochastic-rounding (ternary) path only; full-precision params keep --epsilon so the arm stays a matched baseline against MeZO/TerMeZO. Unset = use --epsilon. For SR the meaningful quantity is epsilon/tau (tau = mean|w|), since the realized perturbation is a full +-tau jump on a 2*eps*|z|/tau fraction of coordinates and its per-coordinate noise/signal is sqrt(tau/(2*eps*|z|)) — at eps=1e-3 on Falcon-E-1B (tau=8.2e-2) that is ~7, i.e. the probe is mostly rounding noise. The ternary update is divided by eps_ter/epsilon so raising it improves the gradient estimate without changing the step size')
    parser.add_argument('--smezo_selection',        type=str,   default='min',      choices=['min','max','random'], help="SMeZO mask: smallest |w|, largest |w|, or uniform random (drawn from --seed)")
    parser.add_argument('--keep_checkpoint',        action='store_true',            help='keep the best finetuned_model.pth after final eval instead of deleting it (needed to later diff BP-flipped ternary weights against the selection masks)')
    parser.add_argument('--ckpt_dir',               type=str,   default=None,       help='root for the best finetuned_model.pth, mirrored by the absolute --save_folder path (e.g. /dev/shm/termezo_ckpts to keep the 6-12GB checkpoint off disk). Unset = inside --save_folder. Logs, CSVs and metric JSONs always stay in --save_folder')
    parser.add_argument('--max_grad_norm',          type=float, default=None,       help='clip BP gradients to this global norm before each optimizer step. Unset (default) = no clipping, matching every BP run recorded so far; enabling it changes training dynamics, so do not mix clipped and unclipped runs in one comparison. 1.0 is the usual value. Only affects training_mode=BP')
    parser.add_argument('--skip_task_eval',         action='store_true',            help='skip the post-training lm-evaluation-harness task-accuracy eval (GSM8K exact-match, HumanEval pass@1) that otherwise runs on generation tasks with an lm_eval_task configured (see src/termezo/tasks/instruction_response.py)')
    parser.add_argument('--task_eval_limit',        type=int,   default=None,       help='evaluate the task-accuracy benchmark on only this many problems instead of the full set (quick smoke test)')
    parser.add_argument('--skip_final_ckpt_eval',   action='store_true',            help='skip the extra last-step-checkpoint test eval and report only the dev-selected (best val_loss/val_acc) checkpoint. By default both are evaluated and logged, tagged [final] and untagged respectively, since dev loss is a weak proxy for the reported task metric and the two picks can disagree')
    parser.add_argument('--log_task_samples',       action='store_true',            help='dump every per-doc generation from the lm-eval task benchmark to task_samples_<task>[_<tag>].json under --save_folder. The empty-prediction counts and a couple of raw previews are printed to the log either way (cheap canary for a prompt/stop-sequence mismatch zeroing the metric)')
    parser.add_argument('--eval_baseline',          action='store_true',            help='before training, eval the untrained model on the test-set metrics and report the fine-tuning delta (baseline -> final) at the end (generation tasks only)')
    parser.add_argument('--eval_baseline_only',     action='store_true',            help='eval the untrained (base) model on the test-set metrics and exit WITHOUT training - a one-off baseline reference for the sweep (generation tasks only)')

    # Config values become defaults; CLI flags win.
    if pre_args.config:
        cfg = _load_config(pre_args.config)
        parser.set_defaults(**cfg)

    args = parser.parse_args(remaining)

    # QZO = TerMeZO with frozen ternary latents; a separate mode keeps its save_folder distinct.
    if args.training_mode == 'QZO':
        args.freeze_ternary_weights = True
        args.tune_gammas = True

    return args
