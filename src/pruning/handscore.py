"""Score a multiple-choice task by hand, on whatever model is handed in.

This exists because every hand-scored check of the Llama-3.1-70B zero-shot
fault was run on a model loaded and nothing else, while the runs that
produced the bad numbers had been through the sequential pass with
`--wbits 8` and carried activation-quant hooks.  Comparing those two is
comparing two things at once.

Called from the driver right where `run_zeroshot` is called, it scores the
same documents on the same object, in the same process, under whatever
quantization and placement that run applied -- so the only difference left
between the two numbers is the harness itself.

Enabled with ZS_HAND=1; ZS_HAND_N sets the document count (default 40).
"""
import os

import torch


def _encode_pair(tok, context, continuation, bos=False):
    """lm-eval's `_encode_pair` for a causal model: encode joined, then split.

    `bos` selects the harness's convention.  lm-eval leaves
    `add_special_tokens` unset whenever `add_bos_token` is None, so the
    tokenizer's default applies and a BOS is prepended to the context -- the
    single token by which the two scorers' inputs differ.  The continuation
    tokens are identical either way, so this changes only what the scored
    tokens are conditioned on.
    """
    n = len(context) - len(context.rstrip())
    if n > 0:
        continuation, context = context[-n:] + continuation, context[:-n]
    whole = tok(context + continuation, add_special_tokens=bos).input_ids
    ctx = tok(context, add_special_tokens=bos).input_ids
    return ctx, whole[len(ctx):]


@torch.no_grad()
def hand_score(model, model_name, device, task_name="arc_easy", n=None):
    """Greedy argmax over summed continuation logprobs, one sequence at a time."""
    from transformers import AutoTokenizer
    import lm_eval.tasks as tasks

    n = n or int(os.environ.get("ZS_HAND_N", "40"))
    BOS = os.environ.get("ZS_HAND_BOS", "0") == "1"
    tok = AutoTokenizer.from_pretrained(model_name)
    task = tasks.TaskManager().load_task_or_group([task_name])[task_name]
    docs = list(task.test_docs())[:n]

    hits = 0
    mine = []   # (argmax, logprobs, gold) per document
    for doc in docs:
        ctx, choices = task.doc_to_text(doc), task.doc_to_choice(doc)
        gold = task.doc_to_target(doc)
        if isinstance(gold, str):
            try:
                gold = int(gold)
            except ValueError:
                gold = choices.index(gold)
        best, arg, lps = None, -1, []
        for ci, ch in enumerate(choices):
            ce, ke = _encode_pair(tok, ctx, " " + ch, bos=BOS)
            ids = torch.tensor([ce + ke], dtype=torch.long)[:, :-1]
            lp = torch.log_softmax(model(ids.to(device)).logits.float(), dim=-1)
            sl = lp[0, len(ce) - 1: len(ce) - 1 + len(ke)]
            s = sl.gather(1, torch.tensor(ke, device=sl.device)
                          .unsqueeze(-1)).sum().item()
            lps.append(s)
            if best is None or s > best:
                best, arg = s, ci
        mine.append((arg, lps, int(gold)))
        hits += int(arg == int(gold))
    acc = hits / len(docs)
    print(f"[hand] {task_name}: acc = {acc:.4f} over {len(docs)} documents, "
          f"one at a time, bos={BOS}")

    if os.environ.get("ZS_HAND_DUMP") != "1":
        return acc

    # Both scorers agree on 8B and disagree by 0.36 on 70B, and every
    # difference in how the requests are built has been ruled out by
    # replicating it.  So stop replicating and read what the harness actually
    # computed: same model, same process, per request.
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    # Run the harness's own code at batch 1 and batch 2 on this same object.
    # Every replication of its request arithmetic scores correctly, so rather
    # than reimplement it again, vary the one axis left -- how many sequences
    # go through the model at once -- inside the harness itself.
    samples = None
    for bs in (1, 2):
        out = lm_eval.simple_evaluate(
            model=HFLM(pretrained=model, tokenizer=model_name, batch_size=bs),
            tasks=[task_name], limit=n, log_samples=True, verbosity="ERROR")
        acc = out["results"][task_name].get("acc,none")
        print(f"[hand] harness batch {bs}: acc = {acc}")
        if bs == 2:
            samples = out["samples"][task_name]
    shown = 0
    agree = 0
    for si, smp in enumerate(samples[:len(mine)]):
        lps = [r[0] for r in smp.get("filtered_resps", smp.get("resps", []))]
        if not lps:
            continue
        h_arg, h_lps, gold = mine[si]
        l_arg = max(range(len(lps)), key=lambda k: lps[k])
        agree += int(l_arg == h_arg)
        if l_arg != h_arg and shown < 6:
            shown += 1
            print(f"[hand] doc {si} gold={gold} hand={h_arg} harness={l_arg}")
            print(f"[hand]    hand    {[round(v, 3) for v in h_lps]}")
            print(f"[hand]    harness {[round(v, 3) for v in lps]}")
    print(f"[hand] the two scorers pick the same answer on "
          f"{agree}/{len(samples[:len(mine)])} documents")
    return acc
