class ZOGradAccumulator:
    """Collects each micro-batch's seeds and projected grads, then replays them all
    in one zo_update every grad_accum_steps."""

    def __init__(self, mezo, num_perturb):
        self.mezo = mezo
        self.num_perturb = num_perturb
        self.is_ternary = hasattr(mezo, '_random_seed_list_tf')
        self.seeds, self.grads = [], []
        self.seeds_tf, self.grads_tf = [], []

    def collect(self):
        mezo, n = self.mezo, self.num_perturb
        self.seeds.extend(mezo.random_seed_list[:n])
        self.grads.extend(mezo.projected_grad_list[:n])
        if self.is_ternary:
            if mezo._do_ternary_this_step:
                self.seeds_tf.extend(mezo._random_seed_list_tf[:n])
                self.grads_tf.extend(mezo._projected_grad_list_tf[:n])
            else:
                self.seeds_tf.extend([0] * n)
                self.grads_tf.extend([0.0] * n)

    def apply(self):
        mezo, n = self.mezo, self.num_perturb
        mezo.random_seed_list = self.seeds
        mezo.projected_grad_list = self.grads
        mezo.args.num_perturb = len(self.seeds)
        if self.is_ternary:
            mezo._random_seed_list_tf = self.seeds_tf
            mezo._projected_grad_list_tf = self.grads_tf
            mezo._do_ternary_this_step = not mezo._freeze_ternary_weights
        mezo.zo_update()
        mezo.args.num_perturb = n
        mezo.random_seed_list = [0] * n
        mezo.projected_grad_list = [0.0] * n
        self.seeds, self.grads = [], []
        if self.is_ternary:
            mezo._random_seed_list_tf = [0] * n
            mezo._projected_grad_list_tf = [0.0] * n
            self.seeds_tf, self.grads_tf = [], []
