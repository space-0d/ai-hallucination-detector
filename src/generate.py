"""One cached pass: greedy answer + token logprobs + 5 samples + label.
Append-only JSONL, resumable. Run: python -m src.generate [--n 2000]"""
import argparse
import json

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import CACHE, GEN_MODEL, MAX_NEW_TOKENS, N, N_SAMPLES, PROMPT, SEED
from .data import label_answer, load_questions

# Qwen's generation_config ships with top_k=20, top_p=0.8, temperature=0.7 and
# repetition_penalty=1.05. Left alone, these silently distort BOTH the greedy
# answer and the "temperature 1.0" samples. Both generate() calls below override them.


def load_model():
    tok = AutoTokenizer.from_pretrained(GEN_MODEL)
    cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        GEN_MODEL, dtype=torch.float16 if cuda else torch.float32, device_map="cuda" if cuda else "cpu"
    )
    model.eval()
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos])
    if tok.eos_token_id is not None:
        stop_ids.add(tok.eos_token_id)
    return tok, model, stop_ids


def first_line_tokens(tok, ids, stop_ids):
    """Cut at the first stop token or newline. Returns (text, n_tokens_kept)."""
    keep = 0
    for i, t in enumerate(ids):
        if t in stop_ids:
            break
        if "\n" in tok.decode(ids[: i + 1]):
            break
        keep = i + 1
    return tok.decode(ids[:keep]).strip(), keep


@torch.no_grad()
def generate_one(tok, model, stop_ids, question, n_samples=N_SAMPLES, max_new_tokens=MAX_NEW_TOKENS):
    prompt = PROMPT.format(question=question)
    inp = tok(prompt, return_tensors="pt").to(model.device)
    plen = inp["input_ids"].shape[1]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # 1) greedy + logprobs
    out = model.generate(
        **inp, do_sample=False, max_new_tokens=max_new_tokens, repetition_penalty=1.0,
        temperature=None, top_p=None, top_k=None, pad_token_id=pad,
        output_scores=True, return_dict_in_generate=True,
    )
    scores = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
    gen_ids = out.sequences[0, plen:].tolist()
    lps = scores[0].float().cpu().tolist()  # float32: fp16 logprobs can overflow to NaN/-inf
    greedy, k = first_line_tokens(tok, gen_ids, stop_ids)
    token_logprobs = lps[:k]

    # 2) samples: pure temperature-1 sampling, no top-k/top-p truncation
    outs = model.generate(
        **inp, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
        num_return_sequences=n_samples, max_new_tokens=max_new_tokens, pad_token_id=pad,
    )
    samples = [first_line_tokens(tok, o[plen:].tolist(), stop_ids)[0] for o in outs]
    return greedy, token_logprobs, samples


def main(n):
    torch.manual_seed(SEED)
    questions = load_questions(n)
    done = set()
    if CACHE.exists():
        with open(CACHE) as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    todo = [q for q in questions if q["id"] not in done]
    print(f"{len(questions)} questions, {len(done)} cached, {len(todo)} to do")
    if not todo:
        return

    tok, model, stop_ids = load_model()
    with open(CACHE, "a") as f:
        for q in tqdm(todo):
            greedy, lps, samples = generate_one(tok, model, stop_ids, q["question"])
            rec = {
                "id": q["id"], "question": q["question"], "gold_aliases": q["gold_aliases"],
                "greedy_answer": greedy, "samples": samples, "token_logprobs": lps,
                "label": label_answer(greedy, q["gold_aliases"]),
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N)
    main(ap.parse_args().n)
