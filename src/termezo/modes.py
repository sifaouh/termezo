# Every ZO mode name contains "ZO": MeZO, TerMeZO, QZO, FIMMeZO, SMeZO, QuZO, QALoRAMeZO.
def is_zo_mode(training_mode):
    return 'ZO' in str(training_mode)


# Modes with a sparse ternary mask; weight_fraction goes into their save folder.
SPARSE_MODES = ('TerMeZO', 'QZO', 'FIMMeZO', 'SMeZO')
