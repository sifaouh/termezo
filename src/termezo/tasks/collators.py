from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import torch
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.utils import PaddingStrategy


@dataclass
class GenerationCollator:
    """Collator for generation: pads and stacks option_len so forward() can mask context from the loss."""

    def __init__(self, tokenizer, pad_to_multiple_of=8):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        option_lens = [f.pop('option_len') for f in features]

        # Pad input_ids / attention_mask via the tokenizer
        input_only = [{'input_ids': f['input_ids']} for f in features]
        batch = self.tokenizer.pad(
            input_only,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors='pt',
        )

        # Pad labels with -100 respecting padding_side
        max_len = batch['input_ids'].shape[1]
        padded_labels = []
        for f in features:
            lbl = f['labels']
            pad_len = max_len - len(lbl)
            if self.tokenizer.padding_side == 'left':
                padded_labels.append([-100] * pad_len + list(lbl))
            else:
                padded_labels.append(list(lbl) + [-100] * pad_len)
        batch['labels'] = torch.tensor(padded_labels, dtype=torch.long)
        batch['option_len'] = torch.tensor(option_lens, dtype=torch.long)

        # Restore option_len so features can be reused safely
        for f, ol in zip(features, option_lens):
            f['option_len'] = ol

        return batch


@dataclass
class DataCollatorWithPaddingAndNesting:
    """Collator for training."""

    tokenizer: PreTrainedTokenizerBase
    padding: Union[bool, str, PaddingStrategy] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    return_tensors: str = "pt"

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        features = [ff for f in features for ff in f]
        batch = self.tokenizer.pad(
            features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors=self.return_tensors,
        )
        if "label" in batch:
            batch["labels"] = batch["label"]
            del batch["label"]
        if "label_ids" in batch:
            batch["labels"] = batch["label_ids"]
            del batch["label_ids"]
        return batch
