import os
import torch
from v1.MasterModel import MasterModel
from v1.MasterTokenizer import MasterTokenizer
import gradio as gr

model, tokenizer, model_status = None, None, "Not Loaded"


DEFAULT_MODEL = "v1/master_model_trained.pth"
FALLBACK_MODEL = "v1/master_model.pt"
# Config used by the older checkpoints, which store only the weights.
LEGACY_CONFIG = dict(embedding_dim=4, num_heads=2, num_layers=3, context_length=32)


def load_model(custom_model_path):
    try:
        tokenizer = MasterTokenizer("v1/tokenizer.json")
        print(
            f"Tokenizer Loaded Successfully, vocab size: {len(tokenizer.vocab)}")

        path = custom_model_path if custom_model_path and os.path.exists(
            custom_model_path) else FALLBACK_MODEL
        checkpoint = torch.load(path, map_location=torch.device('cpu'))

        # New checkpoints (train.py) carry their config; old ones are a bare state_dict.
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            config = checkpoint["config"]
            state_dict = checkpoint["state_dict"]
        else:
            config = dict(LEGACY_CONFIG, vocab_size=len(tokenizer.vocab))
            state_dict = checkpoint

        model = MasterModel(**config, device="cpu")
        model.load_state_dict(state_dict)
        model.eval()
        print(f"Model Loaded Successfully from {path}")
        return model, tokenizer, "Model Loaded Successfully"
    except Exception as e:
        print(f"Failed to Load Model: {str(e)}")
        return None, None, "Model Loading Failed"


try:
    model, tokenizer, model_status = load_model(DEFAULT_MODEL)
except Exception as e:
    print(e)
    print("Model Loading Failed")
    model, tokenizer, model_status = None, None, "Model Loading Failed"

print(f"Model Status: {model_status}")

if model is not None:
    print("Model Loaded Successfully")


def chat_with_model(message, chat_history, max_new_tokens, device="cpu"):
    if model is None or tokenizer is None:
        chat_history.append({"role": "user", "content": message})
        chat_history.append(
            {"role": "assistant", "content": "Model not loaded. Please load a model first."})
        return chat_history

    input_ids = tokenizer.encode(message.lower())
    if len(input_ids) > 25:
        input_ids = input_ids[-25:]  # Truncate to last 25 tokens

    with torch.no_grad():
        output_ids = model.generate(input_ids, max_new_tokens=max_new_tokens)
    
    response = tokenizer.decode(output_ids)
    original_message = tokenizer.decode(input_ids.tolist())
    
    if response.startswith(original_message):
        response = response[len(original_message):]

    response = response.replace("<pad>", "").replace("<unk>", "").strip()
    if len(response) <= 0:
        response = "I am not sure how to respond to that."

    chat_history.append({"role": "user", "content": message})
    chat_history.append({"role": "assistant", "content": response})
    return chat_history

def load_model_from_url(url):
    global model, tokenizer, model_status
    try:
        import requests
        headers = {
            "Accept": "application/octet-stream",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3"
        }
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        
        temp_file = "temp_model.pth"
        with open(temp_file, "wb") as f:
            f.write(response.content)
            
        model, tokenizer, model_status = load_model(temp_file)
        os.remove(temp_file)
        return model_status + " from URL."
    except Exception as e:
        return f"Failed to load model from URL: {str(e)}"

def load_model_from_file(file):
    global model, tokenizer, model_status
    try:
        if file is None:
            return "No file selected."
        
        model, tokenizer, model_status = load_model(file.name)
        return model_status + " from file."
    except Exception as e:
        return f"Failed to load model from file: {str(e)}"
    
with gr.Blocks(title="Master Model Chat") as demo:
    gr.Markdown("# Master Model Chat")
    gr.Markdown(
        "Chat with a custom transformer language model built from scratch.")

    # Simple chat interface
    with gr.Row():
        chatbot = gr.Chatbot(
            height=400,
            min_width=1000,
            elem_id="chatbot",
            type="messages",
        )
        with gr.Column(scale=1):
            msg = gr.Textbox(
                label="Message", placeholder="Enter your message here...", lines=3, elem_id="msg")

            with gr.Row():
                submit = gr.Button("Send", variant="primary")
                clear = gr.Button("Clear")

            max_new_tokens = gr.Slider(1, 30, value=20, step=1, label="Max New Tokens",
                                    elem_id="slider", info="Maximum number of tokens to generate.")

            gr.Markdown("## Load Custom Model")
            with gr.Row():
                custom_model_path = gr.Textbox(
                    placeholder="https://github.com/latifkara/LLM_learning/raw/main/master_model_v3.pth",
                    label="Custom Model URL",
                    scale=4
                )
                load_url_button = gr.Button(
                    "Load Model", variant="primary", scale=1)

            with gr.Row():
                model_file = gr.File(
                    label="Custom Model File",
                    file_types=[".pth", ".pt", ".bin"],
                    scale=4
                )
                load_file_button = gr.Button("Load Model", variant="primary")

            status = gr.Textbox(
                label="Model Status",
                value=model_status,
                interactive=False
            )

            def send_message(message, chat_history, max_new_tokens):
                chat_history = chat_history or []
                if not message.strip():
                    return chat_history, ""

                return chat_with_model(message, chat_history, int(max_new_tokens)), ""

            
            submit.click(
                send_message,
                inputs=[msg, chatbot,
                        max_new_tokens],
                outputs=[chatbot, msg]
            )
            
            msg.submit(
                send_message,
                inputs=[msg, chatbot,
                        max_new_tokens],
                outputs=[chatbot, msg],
            )
            
            clear.click(lambda: [], None, chatbot)
            
            load_url_button.click(
                fn=lambda url: load_model_from_url(url),
                inputs=custom_model_path,
                outputs=[status]
            )
        
            load_file_button.click(
                load_model_from_file,
                inputs=model_file,
                outputs=[status] 
            )
            
if __name__ == "__main__":
    demo.launch(debug=True, share=True)
