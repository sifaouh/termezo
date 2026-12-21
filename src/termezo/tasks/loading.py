import logging

from termezo.utils.log_setup import configure_logging

# Set up logging before the dataset libraries get imported below.
configure_logging()
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

from torch.utils.data import Dataset, DataLoader  # noqa: E402

from termezo.utils.seed import set_seed  # noqa: E402
from .collators import DataCollatorWithPaddingAndNesting, GenerationCollator  # noqa: E402
from .prompting import encode_prompt  # noqa: E402
from .registry import get_task  # noqa: E402


class HFDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def _convert(samples, tokenizer, task, args):
    """Convert samples to an HF-compatible dataset."""
    data = []
    skipped = 0
    for sample in samples:
        encoded_candidates, option_lens = encode_prompt(
            task, task.get_template(), [], sample, tokenizer,
            max_length=args.max_length, generation=task.generation, generation_with_gold=True,
            max_new_tokens=args.max_new_tokens
        )
        if encoded_candidates is None:
            skipped += 1
            continue
        if task.generation:
            correct_candidate_id = 0
        elif isinstance(sample.correct_candidate, list):
            correct_candidate_id = sample.candidates.index(sample.correct_candidate[0])
        else:
            correct_candidate_id = sample.candidates.index(sample.correct_candidate)

        if args.non_diff:
            # Non-differentiable objective: no teacher forcing, so drop the answer part
            encoded_candidates[correct_candidate_id] = encoded_candidates[correct_candidate_id][
                                                        :-option_lens[correct_candidate_id]]

        if args.train_as_classification:
            # For classification, we provide the label as the correct candidate id
            data.append([{"input_ids": encoded_candidates[_i], "labels": correct_candidate_id,
                            "option_len": option_lens[_i], "num_options": len(sample.candidates)} for _i in
                            range(len(encoded_candidates))])
        elif args.only_train_option:
            # LM-style teacher forcing
            if args.non_diff:
                # Keep the gold answer for F1/acc
                data.append({"input_ids": encoded_candidates[correct_candidate_id],
                                "labels": encoded_candidates[correct_candidate_id],
                                "option_len": option_lens[correct_candidate_id], "gold": sample.correct_candidate})
            else:
                data.append({"input_ids": encoded_candidates[correct_candidate_id],
                                "labels": encoded_candidates[correct_candidate_id],
                                "option_len": option_lens[correct_candidate_id]})
        else:
            data.append({"input_ids": encoded_candidates[correct_candidate_id],
                            "labels": encoded_candidates[correct_candidate_id]})
    if skipped:
        logger.info(f"Filtered {skipped}/{len(samples)} samples that exceeded max_length={args.max_length}")
    return data


# Small train sets (<1500): MeZO caps dev at 100.
_SMALL_TRAIN_SET_TASKS = ("CB", "Copa")


def get_data(args, tokenizer):
    """
    Load the task and build dataloaders (MeZO protocol): num_train/num_dev from the
    train split (dev for monitoring/checkpoint selection), num_eval test examples
    from the validation split (reported).
    """
    args.max_length = getattr(args, 'max_len', 1024)
    args.non_diff = False

    set_seed(args.seed)

    task = get_task(args.task_name)
    # Eval generation cap; also the room encode_prompt() reserves. Default 50 suits short
    # QA; long-output tasks override Dataset.max_new_tokens.
    args.max_new_tokens = getattr(task, 'max_new_tokens', 50)
    # Generation: answer-only teacher forcing; classification: multi-candidate log-prob scoring.
    args.train_as_classification = not task.generation
    args.only_train_option = task.generation

    train_set_seed = args.train_set_seed if getattr(args, 'train_set_seed', None) is not None else args.seed
    num_dev = getattr(args, 'num_dev', None)
    if num_dev and args.task_name in _SMALL_TRAIN_SET_TASKS:
        num_dev = min(num_dev, 100)
    num_train = getattr(args, 'num_train', 0) or len(task.samples['train'])
    num_eval = getattr(args, 'num_eval', None)

    if num_dev:
        combined = task.sample_train_sets(num_train=num_train, num_dev=num_dev, seed=train_set_seed)[0]
        dev_samples = combined[-num_dev:]
        train_samples = combined[:-num_dev]
    else:
        train_samples = task.sample_train_sets(num_train=num_train, seed=train_set_seed)[0]
        dev_samples = train_samples

    test_samples = task.sample_subset(data_split="valid", seed=train_set_seed, num=num_eval) if num_eval else task.valid_samples

    train_data = HFDataset(_convert(train_samples, tokenizer, task, args))
    dev_data = HFDataset(_convert(dev_samples, tokenizer, task, args))
    test_data = HFDataset(_convert(test_samples, tokenizer, task, args))

    tokenizer.padding_side = "left"

    if task.generation:
        data_collator = GenerationCollator(tokenizer, pad_to_multiple_of=8)
    else:
        data_collator = DataCollatorWithPaddingAndNesting(tokenizer, pad_to_multiple_of=8)
    train_dataloader = DataLoader(train_data, batch_size=args.ft_batch_size, collate_fn=data_collator, shuffle=True, num_workers=4, persistent_workers=True)
    dev_dataloader = DataLoader(dev_data, batch_size=args.ft_batch_size, collate_fn=data_collator, num_workers=4, persistent_workers=True)
    test_dataloader = DataLoader(test_data, batch_size=args.ft_batch_size, collate_fn=data_collator, num_workers=4, persistent_workers=True)

    # For generation tasks, pass raw samples so the trainer can compute F1
    gen_eval_info = (task, dev_samples, test_samples) if task.generation else None

    return train_dataloader, dev_dataloader, data_collator, gen_eval_info, test_dataloader
