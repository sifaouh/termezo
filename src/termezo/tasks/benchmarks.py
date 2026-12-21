import numpy as np
from datasets import load_dataset

from .base import Dataset, Sample
from .templates import (
    BoolQTemplate,
    BoolQTemplateV2,
    BoolQTemplateV3,
    CBTemplate,
    CopaTemplate,
    DROPTemplate,
    MNLITemplate,
    MultiRCTemplate,
    PubMedQAQwenChatTemplate,
    PubMedQATemplate,
    RTETemplate,
    ReCoRDTemplateGPT3,
    SNLITemplate,
    SQuADv2Template,
    SST2Template,
    SST5Template,
    TOFUTemplate,
    WICTemplate,
    WSCTemplate,
)


class SST2Dataset(Dataset):
    train_sep = "\n\n"

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)

    def load_dataset(self, path, **kwargs):
        d = load_dataset('nyu-mll/glue', 'sst2')
        train_d = d["train"]
        validation_d = d["validation"]

        train_samples = [self.build_sample(example) for example in train_d]
        valid_samples = [self.build_sample(example) for example in validation_d]
        test_samples = valid_samples

        self.samples = {"train": train_samples, "valid": valid_samples, "test": test_samples}

    # for generative tasks, candidates are []
    def build_sample(self, example):
        label = int(example["label"])
        return Sample(id=example["idx"], data=example, correct_candidate=label, candidates=[0, 1])

    def get_template(self, template_version=0):
        return {0: SST2Template}[template_version]()


class CopaDataset(Dataset):
    train_sep = "\n\n"
    mixed_set = False

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)

    def load_dataset(self, path, **kwargs):
        train_examples = load_dataset('aps/super_glue', "copa")["train"]
        valid_examples = load_dataset('aps/super_glue', "copa")["validation"]

        train_samples = [self.build_sample(example) for example in train_examples]
        valid_samples = [self.build_sample(example) for example in valid_examples]

        test_samples = valid_samples
        self.samples = {"train": train_samples, "valid": valid_samples, "test": test_samples}

    # for generative tasks, candidates are []
    def build_sample(self, example):
        sample = \
            Sample(
                id=example["idx"],
                data=example,
                candidates=[example["choice1"], example["choice2"]],
                correct_candidate=example[f"choice{example['label'] + 1}"],
            )

        return sample

    def get_template(self, template_version=0):
        return {0: CopaTemplate}[template_version]()


class BoolQDataset(Dataset):
    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)

    def load_dataset(self, path, **kwargs):
        d = load_dataset("google/boolq")
        train_set = d["train"]
        valid_set = d["validation"]


        train_samples = [self.build_sample(example) for example in train_set]
        valid_samples = [self.build_sample(example) for example in valid_set]

        test_samples = valid_samples

        self.samples = {"train": train_samples, "valid": valid_samples, "test":test_samples}

    def build_sample(self, example):
        sample = \
            Sample(
                data=example,
                candidates=["Yes", "No"],
                correct_candidate="Yes" if example["answer"] else "No",
            )

        return sample

    def get_template(self, template_version=2):
        return {0: BoolQTemplate, 1: BoolQTemplateV2, 2: BoolQTemplateV3}[template_version]()


class MultiRCDataset(Dataset):

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)

    def load_dataset(self, path, **kwargs):
        d = load_dataset("aps/super_glue", "multirc")
        train_set = d["train"]
        valid_set = d["validation"]

        train_samples = [self.build_sample(example) for example in train_set]
        valid_samples = [self.build_sample(example) for example in valid_set]

        test_samples = valid_samples
        self.samples = {"train": train_samples, "valid": valid_samples, "test": test_samples}

    def build_sample(self, example):
        sample = \
            Sample(
                data=example,
                candidates=[0, 1],
                correct_candidate=example['label']
            )

        return sample

    def get_template(self, template_version=0):
        return {0: MultiRCTemplate}[template_version]()


class CBDataset(Dataset):

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)

    def load_dataset(self, path, **kwargs):
        d = load_dataset("aps/super_glue", "cb")
        train_set = d["train"]
        valid_set = d["validation"]

        train_samples = [self.build_sample(example) for example in train_set]
        valid_samples = [self.build_sample(example) for example in valid_set]

        test_samples = valid_samples

        self.samples = {"train": train_samples, "valid": valid_samples, "test": test_samples}

    def build_sample(self, example):
        sample = \
            Sample(
                data=example,
                candidates=[0, 1, 2],
                correct_candidate=example['label']
            )

        return sample

    def get_template(self, template_version=0):
        return {0: CBTemplate}[template_version]()


class WICDataset(Dataset):

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)

    def load_dataset(self, path, **kwargs):
        d = load_dataset("aps/super_glue", "wic")
        train_set = d["train"]
        valid_set = d["validation"]

        train_samples = [self.build_sample(example) for example in train_set]
        valid_samples = [self.build_sample(example) for example in valid_set]

        test_samples = valid_samples

        self.samples = {"train": train_samples, "valid": valid_samples, "test": test_samples}

    def build_sample(self, example):
        sample = \
            Sample(
                data=example,
                candidates=[0, 1],
                correct_candidate=example['label']
            )

        return sample

    def get_template(self, template_version=0):
        return {0: WICTemplate}[template_version]()


class WSCDataset(Dataset):

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)

    def load_dataset(self, path, **kwargs):
        d = load_dataset("aps/super_glue", "wsc.fixed")
        train_set = d["train"]
        valid_set = d["validation"]

        train_samples = [self.build_sample(example) for example in train_set]
        valid_samples = [self.build_sample(example) for example in valid_set]

        test_samples = valid_samples
        self.samples = {"train": train_samples, "valid": valid_samples, "test": test_samples}

    def build_sample(self, example):
        sample = \
            Sample(
                data=example,
                candidates=[0, 1],
                correct_candidate=example['label']
            )

        return sample

    def get_template(self, template_version=0):
        return {0: WSCTemplate}[template_version]()


class ReCoRDDataset(Dataset):

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)

    def load_dataset(self, path, **kwargs):
        d = load_dataset("aps/super_glue", "record")
        train_set = d["train"]
        valid_set = d["validation"]

        train_samples = [self.build_sample(example) for example in train_set]
        valid_samples = [self.build_sample(example) for example in valid_set]

        test_samples = valid_samples

        self.samples = {"train": train_samples, "valid": valid_samples, "test":test_samples}

    def build_sample(self, example):
        sample = \
            Sample(
                data=example,
                candidates=example['entities'],
                correct_candidate=example['answers']
            )

        return sample

    def get_template(self, template_version=0):
        return {0: ReCoRDTemplateGPT3}[template_version]()


class RTEDataset(Dataset):

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)

    def load_dataset(self, path, **kwargs):
        d = load_dataset("aps/super_glue", "rte")
        train_set = d["train"]
        valid_set = d["validation"]


        train_samples = [self.build_sample(example) for example in train_set]
        valid_samples = [self.build_sample(example) for example in valid_set]

        test_set = valid_set
        self.samples = {"train": train_samples, "valid": valid_samples, "test": test_set}

    def build_sample(self, example):
        sample = \
            Sample(
                data=example,
                candidates=[0, 1],
                correct_candidate=example['label']
            )

        return sample

    def get_template(self, template_version=0):
        return {0: RTETemplate}[template_version]()


class SQuADDataset(Dataset):
    metric_name = "f1"
    generation = True

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset()

    def load_dataset(self):
        dataset = load_dataset("rajpurkar/squad")
        train_examples = dataset["train"]
        valid_examples = dataset["validation"]

        train_samples = [self.build_sample(example, idx) for idx, example in enumerate(train_examples)]
        valid_samples = [self.build_sample(example, idx) for idx, example in enumerate(valid_examples)]

        test_samples = valid_samples

        self.samples = {"train": train_samples, "valid": valid_samples, "test": test_samples}

    # for generative tasks, candidates are []
    def build_sample(self, example, idx):
        answers = example['answers']['text']
        assert len(answers) > 0
        return Sample(
            id=idx,
            data={
                "title": example['title'],
                "context": example['context'],
                "question": example['question'],
                "answers": answers
            },
            candidates=None,
            correct_candidate=answers
        )

    def get_template(self, template_version=0):
        return {0: SQuADv2Template}[template_version]()


class DROPDataset(Dataset):
    metric_name = "f1"
    generation = True

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset()

    def load_dataset(self):
        dataset = load_dataset("ucinlp/drop")
        train_examples = dataset["train"]
        valid_examples = dataset["validation"]

        train_samples = [self.build_sample(example, idx) for idx, example in enumerate(train_examples)]
        valid_samples = [self.build_sample(example, idx) for idx, example in enumerate(valid_examples)]

        test_samples = valid_samples

        self.samples = {"train": train_samples, "valid": valid_samples, "test": test_samples}

    # for generative tasks, candidates are []
    def build_sample(self, example, idx):
        answers = example['answers_spans']['spans']
        assert len(answers) > 0
        return Sample(
            id=idx,
            data={
                "context": example['passage'],
                "question": example['question'],
                "answers": answers
            },
            candidates=None,
            correct_candidate=answers
        )

    def get_template(self, template_version=0):
        return {0: DROPTemplate}[template_version]()


class TOFUDataset(Dataset):
    metric_name = "f1"
    generation = True

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset()

    def load_dataset(self):
        # TOFU has only a train split (4000 QA); carve a fixed-seed validation slice.
        dataset = load_dataset("locuslab/TOFU", "full")["train"]
        split = dataset.train_test_split(test_size=0.1, seed=0)
        train_examples, valid_examples = split["train"], split["test"]

        train_samples = [self.build_sample(example, idx) for idx, example in enumerate(train_examples)]
        valid_samples = [self.build_sample(example, idx) for idx, example in enumerate(valid_examples)]
        test_samples = valid_samples

        self.samples = {"train": train_samples, "valid": valid_samples, "test": test_samples}

    # for generative tasks, candidates are None
    def build_sample(self, example, idx):
        answer = example["answer"]
        return Sample(
            id=idx,
            data={
                "question": example["question"],
                "answers": [answer]
            },
            candidates=None,
            correct_candidate=[answer]
        )

    def get_template(self, template_version=0):
        return {0: TOFUTemplate}[template_version]()


class MNLIDataset(Dataset):
    train_sep = "\n\n"

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)

    def load_dataset(self, path, **kwargs):
        d = load_dataset('nyu-mll/glue', 'mnli')
        train_d = d["train"]
        validation_d = d["validation_matched"]

        train_samples = [self.build_sample(example) for example in train_d]
        valid_samples = [self.build_sample(example) for example in validation_d]

        test_samples = valid_samples

        self.samples = {"train": train_samples, "valid": valid_samples, "test": test_samples}

    # for generative tasks, candidates are []
    def build_sample(self, example):
        label = int(example["label"])
        return Sample(id=example["idx"], data=example, correct_candidate=label, candidates=[0, 1, 2])

    def get_template(self, template_version=0):
        return {0: MNLITemplate}[template_version]()


class SNLIDataset(Dataset):
    train_sep = "\n\n"

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)

    def load_dataset(self, path, **kwargs):
        d = load_dataset('stanfordnlp/snli')
        train_d = d["train"]
        validation_d = d["validation"]

        train_samples = [self.build_sample(example) for example in train_d]
        valid_samples = [self.build_sample(example) for example in validation_d]

        test_samples = valid_samples

        self.samples = {"train": train_samples, "valid": valid_samples, "test": test_samples}

    # for generative tasks, candidates are []
    def build_sample(self, example):
        label = int(example["label"])
        return Sample(id=example["idx"], data=example, correct_candidate=label, candidates=[0, 1, 2])

    def get_template(self, template_version=0):
        return {0: SNLITemplate}[template_version]()

    

class PubMedQADataset(Dataset):

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)

    def load_dataset(self, path, **kwargs):
        # Train on pqa_artificial (211k) to avoid overfitting pqa_labeled's 1k; eval on held-out pqa_labeled.
        labeled = list(load_dataset("qiaojin/PubMedQA", "pqa_labeled")["train"])
        artificial = list(load_dataset("qiaojin/PubMedQA", "pqa_artificial")["train"])

        valid_examples = labeled[500:]   # 500 expert-annotated examples for eval

        train_samples = [self.build_sample(e) for e in artificial]
        valid_samples = [self.build_sample(e) for e in valid_examples]
        test_samples = valid_samples

        self.samples = {"train": train_samples, "valid": valid_samples, "test": test_samples}

    def build_sample(self, example):
        return Sample(
            data=example,
            candidates=["yes", "no", "maybe"],
            correct_candidate=example["final_decision"],
        )

    def get_template(self, template_version=0):
        return {0: PubMedQATemplate}[template_version]()


class PubMedQABalDataset(PubMedQADataset):
    """PubMedQA for Qwen3 chat models with a class-balanced train pool: pqa_artificial is 93% yes / 7% no (no 'maybe'),
    while the expert-labeled eval set is 55/36/9, so random sampling mostly teaches 'yes'.
    Keeps every 'no' and an equal random number of 'yes'; eval is unchanged."""

    def load_dataset(self, path, **kwargs):
        super().load_dataset(path, **kwargs)
        train = self.samples["train"]
        no = [s for s in train if s.correct_candidate == "no"]
        yes = [s for s in train if s.correct_candidate == "yes"]
        rng = np.random.RandomState(0)
        yes = [yes[i] for i in rng.permutation(len(yes))[:len(no)]]
        pool = no + yes
        self.samples["train"] = [pool[i] for i in rng.permutation(len(pool))]

    def get_template(self, template_version=0):
        # Qwen3 chat format (non-thinking): the raw-completion prompt scores at chance on an instruct model.
        return {0: PubMedQAQwenChatTemplate}[template_version]()


class SST5Dataset(Dataset):
    train_sep = "\n\n"

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset(subtask, **kwargs)

    def load_dataset(self, path, **kwargs):
        d = load_dataset('SetFit/sst5')
        train_d = d["train"]
        validation_d = d["validation"]
        test_d = d["test"]

        train_samples = [self.build_sample(i, example) for i, example in enumerate(train_d)]
        valid_samples = [self.build_sample(i, example) for i, example in enumerate(validation_d)]
        test_samples = [self.build_sample(i, example) for i, example in enumerate(test_d)]

        self.samples = {"train": train_samples, "valid": valid_samples, "test": test_samples}

    def build_sample(self, idx, example):
        label = int(example["label"])
        return Sample(id=idx, data=example, correct_candidate=label, candidates=[0, 1, 2, 3, 4])

    def get_template(self, template_version=0):
        return {0: SST5Template}[template_version]()
