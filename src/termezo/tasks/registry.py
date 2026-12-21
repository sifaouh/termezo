from .base import TASK_CLASSES

# Importing these defines (and so registers) every task class.
from . import benchmarks, countdown, finqa, instruction_response  # noqa: F401


def get_task(task_name):
    aa = task_name.split("__")
    if len(aa) == 2:
        task_group, subtask = aa
    else:
        task_group = aa[0]
        subtask = None
    class_ = TASK_CLASSES.get(f"{task_group}Dataset")
    if class_ is None:
        raise ValueError(f"Unknown task_name '{task_name}'. Known: "
                         f"{sorted(k[:-len('Dataset')] for k in TASK_CLASSES)}")
    instance = class_(subtask)
    return instance
