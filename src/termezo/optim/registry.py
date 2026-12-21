from termezo.optim.mezo import MeZO
from termezo.optim.termezo import TerMeZO
from termezo.optim.qalora import QALoRAMeZO
from termezo.optim.fisher_mezo import FIMMeZO
from termezo.optim.quzo import QuZO
from termezo.optim.sparse_mezo import SMeZO

# --training_mode -> ZO optimizer. QZO is TerMeZO with frozen latents (see cli.parse_args).
ZO_OPTIMIZERS = {
    'MeZO': MeZO,
    'TerMeZO': TerMeZO,
    'QZO': TerMeZO,
    'QALoRAMeZO': QALoRAMeZO,
    'FIMMeZO': FIMMeZO,
    'SMeZO': SMeZO,
    'QuZO': QuZO,
}
