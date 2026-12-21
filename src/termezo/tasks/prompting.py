import logging

logger = logging.getLogger(__name__)


def encode_prompt(task, template, train_samples, eval_sample, tokenizer, max_length, sfc=False, icl_sfc=False, generation=False, generation_with_gold=False, max_new_tokens=None):
    """
    Encode prompts for eval_sample (with train_samples as demonstrations).
    - sfc / icl_sfc: calibration prompts (https://arxiv.org/abs/2104.08315)
    - generation_with_gold: include the gold answer (for training)
    - max_new_tokens: room reserved for generation (generation tasks only)
    Returns (encodings, option_lens): one token list and option length per candidate.
    """

    # Demonstrations for ICL
    train_prompts = [template.verbalize(sample, sample.correct_candidate).strip() for sample in train_samples]
    train_prompts = task.train_sep.join(train_prompts).strip()
    
    # sfc / icl_sfc: calibration example
    if sfc or icl_sfc:
        encode_fn = template.encode_sfc; verbalize_fn = template.verbalize_sfc
    else: 
        encode_fn = template.encode; verbalize_fn = template.verbalize 
            
    unverbalized_eval_prompt = encode_fn(eval_sample).strip(' ')
    if not generation:
        # One prompt per candidate (class or choice)
        verbalized_eval_prompts = [verbalize_fn(eval_sample, cand).strip(' ') for cand in eval_sample.candidates]
        unverbalized_eval_prompt_length = len(tokenizer.encode(unverbalized_eval_prompt))
        option_lens = [(len(tokenizer.encode(verbalized_eval_prompt)) - unverbalized_eval_prompt_length) for verbalized_eval_prompt in verbalized_eval_prompts]

        if sfc:
            # Without demonstrations
            final_prompts = verbalized_eval_prompts 
        else:
            # With demonstrations
            final_prompts = [(train_prompts + task.train_sep + eval_prompt).lstrip().strip(' ') for eval_prompt in verbalized_eval_prompts] 
    else:
        assert not sfc and not icl_sfc, "Generation tasks do not support SFC"
        if generation_with_gold:
            verbalized_eval_prompts = [verbalize_fn(eval_sample, eval_sample.correct_candidate)]
            unverbalized_eval_prompt_length = len(tokenizer.encode(unverbalized_eval_prompt))
            option_lens = [(len(tokenizer.encode(verbalized_eval_prompt)) - unverbalized_eval_prompt_length) for verbalized_eval_prompt in verbalized_eval_prompts]
            final_prompts = [(train_prompts + task.train_sep + eval_prompt).lstrip().strip(' ') for eval_prompt in verbalized_eval_prompts] 
        else:
            option_lens = [0]
            final_prompts = [(train_prompts + task.train_sep + unverbalized_eval_prompt).lstrip().strip(' ')]

    # Tokenize
    encodings = [tokenizer.encode(final_prompt) for final_prompt in final_prompts]

    # Append EOS after the gold answer so the model learns to stop ("\n" alone
    # doesn't halt greedy decoding).
    if generation and generation_with_gold and tokenizer.eos_token_id is not None:
        encodings = [encoding + [tokenizer.eos_token_id] for encoding in encodings]
        option_lens = [option_len + 1 for option_len in option_lens]

    # Truncate (left truncate as demonstrations are less important)
    if generation and max_new_tokens is not None:
        max_length = max_length - max_new_tokens

    if any([len(encoding) > max_length for encoding in encodings]):
        logger.warn("Exceed max length — sample skipped")
        return None, None
    # Preserve BOS if auto-prepended (detected from the encoding; add_bos_token often isn't exposed)
    bos_id = tokenizer.bos_token_id
    has_bos = (bos_id is not None and
               len(encodings[0]) > 0 and encodings[0][0] == bos_id)
    if has_bos:
        encodings = [encoding[0:1] + encoding[1:][-(max_length-1):] for encoding in encodings]
    else:
        encodings = [encoding[-max_length:] for encoding in encodings]
   
    return encodings, option_lens
