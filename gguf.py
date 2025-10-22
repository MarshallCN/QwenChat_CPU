# app.py
import os
import json
from pathlib import Path
from datetime import datetime
from llama_cpp import Llama

import gradio as gr
from huggingface_hub import hf_hub_download

model = Llama.from_pretrained(
	repo_id="bartowski/Qwen2.5-0.5B-Instruct-GGUF",
	filename="Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
)

assistant_name = "Nova"; 
user_name = "Marshall"
persona = f"""
- Your name is {assistant_name}.
- Address the user as "{user_name}" when appropriate.
- Do NOT prefix.
- Output Markdown; code in fenced blocks with a language tag.
- Answer concisely, but do return give empty feedback.
""".strip()
# ---------- Qwen chat template (no tools) ----------
def render_qwen(messages, add_generation_prompt=True) -> str:
    """
    Convert OpenAI-style messages to Qwen2.5 Instruct format:
      <|im_start|>system ... <|im_end|>
      <|im_start|>user ...   <|im_end|>
      <|im_start|>assistant  (generation continues here)
    """
    # System prompt
    if messages and messages[0].get("role") == "system":
        sys_txt = messages[0]["content"]
        rest = messages[1:]
    else:
        sys_txt = persona
        rest = messages

    parts = [f"<|im_start|>system\n{sys_txt}<|im_end|>\n"]
    for m in rest:
        role = m["role"]
        if role not in ("user", "assistant"):
            # ignore other roles for simplicity
            continue
        parts.append(f"<|im_start|>{role}\n{m['content']}<|im_end|>\n")

    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)

STOP_TOKENS = ["<|im_end|>", "<|endoftext|>"]

# ---------- Gradio callbacks ----------
def ensure_system(messages, sys_prompt):
    """Guarantee a system message at index 0."""
    if not messages or messages[0].get("role") != "system":
        return [{"role": "system", "content": sys_prompt}]
    # make sure system content follows latest textbox
    messages = messages.copy()
    messages[0] = {"role": "system", "content": sys_prompt}
    return messages

def visible_chat(messages):
    """Hide system from chat display."""
    return [m for m in messages if m["role"] in ("user", "assistant")]

def on_new_session(sys_prompt):
    messages = [{"role": "system", "content": sys_prompt.strip()}]
    return messages, visible_chat(messages)

def on_send(user_text, messages, sys_prompt, temperature, top_p, max_new_tokens, repetition_penalty):
    user_text = (user_text or "").strip()
    if not user_text:
        return gr.update(), messages, visible_chat(messages)  # no change

    # 1) make sure system is present/updated
    messages = ensure_system(messages, sys_prompt.strip())

    # 2) append user, render, generate
    messages = messages + [{"role": "user", "content": user_text}]
    prompt = render_qwen(messages, add_generation_prompt=True)

    result = None
    try:
        # Preferred: explicit completion API (returns dict)
        result = model.create_completion(
            prompt=prompt,
            temperature=float(temperature),
            top_p=float(top_p),
            max_tokens=int(max_new_tokens),
            repeat_penalty=float(repetition_penalty),
            stop=STOP_TOKENS,
        )
        reply = result['choices'][0]['text'].strip()
    except Exception:
        # Fallback: __call__ API (may return str or dict depending on version)
        _out = model(
            prompt,
            temperature=float(temperature),
            top_p=float(top_p),
            max_tokens=int(max_new_tokens),
            repeat_penalty=float(repetition_penalty),
            stop=STOP_TOKENS,
        )
        if isinstance(_out, dict):
            reply = _out.get('choices', [{}])[0].get('text', '').strip()
        else:
            reply = str(_out).strip()


    # 3) append assistant
    messages = messages + [{"role": "assistant", "content": reply}]
    return "", messages, visible_chat(messages)

def on_download(messages):
    # Save current conversation (including system) as JSON and return file path
    out_dir = Path("./exports")
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = datetime.utcnow().strftime("chat_%Y%m%dT%H%M%SZ.json")
    fpath = out_dir / fname
    with fpath.open("w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)
    return str(fpath)

# ---------- UI ----------
with gr.Blocks(title="Qwen Chat") as demo:
    gr.Markdown("## 🧠 Qwen Chat")

    with gr.Row():
        with gr.Column(scale=3):
            sys_prompt = gr.Textbox(
                label="System prompt",
                value=(
                    "You are Qwen, a helpful assistant named Nova. "
                    "Use concise British English. Output Markdown."
                ),
                lines=6,
                show_label=True,
            )
            new_btn = gr.Button("New session", variant="secondary")
            dl_btn = gr.Button("Download JSON", variant="secondary")
            dl_file = gr.File(label="", visible=True)

            with gr.Accordion("Generation settings", open=False):
                temperature = gr.Slider(0.0, 2.0, value=0.7, step=0.05, label="temperature")
                top_p = gr.Slider(0.1, 1.0, value=0.95, step=0.01, label="top_p")
                max_new_tokens = gr.Slider(16, 1024, value=256, step=16, label="max_new_tokens")
                repetition_penalty = gr.Slider(1.0, 2.0, value=1.07, step=0.01, label="repetition_penalty")

        with gr.Column(scale=9):
            chat = gr.Chatbot(
                label="Chat",
                height=560,
                render_markdown=True,
                type="messages",   # OpenAI-style: {role, content}
            )
            user_box = gr.Textbox(
                label="Your message",
                placeholder="Type and press Enter…",
                autofocus=True,
            )
            send = gr.Button("Send", variant="primary")

    # States
    messages = gr.State([])

    # Events
    new_btn.click(
        on_new_session,
        inputs=[sys_prompt],
        outputs=[messages, chat],
    )

    user_box.submit(
        on_send,
        inputs=[user_box, messages, sys_prompt, temperature, top_p, max_new_tokens, repetition_penalty],
        outputs=[user_box, messages, chat],
    )
    send.click(
        on_send,
        inputs=[user_box, messages, sys_prompt, temperature, top_p, max_new_tokens, repetition_penalty],
        outputs=[user_box, messages, chat],
    )

    dl_btn.click(
        on_download,
        inputs=[messages],
        outputs=[dl_file],
    )

if __name__ == "__main__":
    # Queue enables concurrency + progress; share not needed on Spaces
    demo.queue().launch()
