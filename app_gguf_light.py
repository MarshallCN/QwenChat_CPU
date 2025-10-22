import gradio as gr
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

llm = Llama.from_pretrained(
	repo_id="bartowski/Qwen2.5-0.5B-Instruct-GGUF",
	filename="Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
)
def chat_fn(history, message):
    # history is list[dict(role, content)] with type='messages' in Gradio
    messages = [{"role": m["role"], "content": m["content"]} for m in history] + [
        {"role": "user", "content": message}
    ]
    # If chat_template is embedded (this model has it), llama.cpp will format for you:
    out = llm.create_chat_completion(messages=messages, max_tokens=256, temperature=0.7)
    reply = out["choices"][0]["message"]["content"]
    history = history + [{"role": "user", "content": message},
                         {"role": "assistant", "content": reply}]
    return history, ""

with gr.Blocks() as demo:
    gr.Markdown("## Qwen2.5 Chat")
    chat = gr.Chatbot(type="messages", height=500)
    msg = gr.Textbox(placeholder="Ask me anything…", container=True)
    send = gr.Button("Send", variant="primary")
    msg.submit(chat_fn, [chat, msg], [chat, msg])
    send.click(chat_fn, [chat, msg], [chat, msg])

demo.launch()
