"""Gradio demo.  python app.py [--share]   (Colab: use --share for a public link)"""
import argparse

import gradio as gr

from src.detector import Detector

EXAMPLES = [
    "Which element has the chemical symbol Au?",
    "Who wrote the novel 'Moby-Dick'?",
    "What is the capital of Australia?",
    "Which river flows through Baghdad?",
    "Who painted 'The Persistence of Memory'?",
    "Which Shakespeare play features the character Shylock?",
    "Who was the second person to walk on the moon?",
    "What is the tallest mountain in Africa?",
    "Which composer wrote 'The Rite of Spring'?",
    "Which English king was known as 'the Confessor'?",
]

det = Detector(n_samples=5)  # loaded once at startup


def level(risk):
    if risk < 0.30:
        return "LOW RISK", "#2e9e5b"
    if risk <= 0.70:
        return "MEDIUM RISK", "#d4a017"
    return "HIGH RISK", "#c0392b"


def run(question):
    if not question.strip():
        return "", "<i>Enter a question.</i>", "", {}
    try:
        r = det.score(question)
    except Exception as e:  # keep the demo alive on any failure
        return "", f"<b>Error:</b> {e}", "", {}
    label, color = level(r["risk"])
    bar = (f"<div style='font-weight:600;color:{color}'>{label}: P(hallucinated) = {r['risk']:.0%}</div>"
           f"<div style='background:#ddd;border-radius:6px;height:16px'>"
           f"<div style='width:{r['risk']*100:.0f}%;background:{color};height:16px;border-radius:6px'></div></div>")
    return r["answer"], bar, r["evidence"], {**{k: round(float(v), 4) for k, v in r["signals"].items()}, "samples": r["samples"]}


with gr.Blocks(title="Hallucination detector") as demo:
    gr.Markdown("# Black-box hallucination detector\nAsk a trivia question. A small LLM answers; we estimate how likely the answer is wrong "
                "from self-consistency, Wikipedia NLI, and token confidence. Measures agreement with Wikipedia and the model's own behavior, not absolute truth.")
    q = gr.Textbox(label="Question")
    btn = gr.Button("Check")
    ans = gr.Textbox(label="Model answer", interactive=False)
    bar = gr.HTML()
    with gr.Accordion("Evidence and signal breakdown", open=False):
        ev = gr.Textbox(label="Wikipedia evidence", lines=6, interactive=False)
        sig = gr.JSON(label="Signals")
    gr.Examples(EXAMPLES, inputs=q)
    btn.click(run, q, [ans, bar, ev, sig])
    q.submit(run, q, [ans, bar, ev, sig])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    demo.launch(share=ap.parse_args().share)
