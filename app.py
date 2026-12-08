import importlib
import os
import torch
import gradio as gr

VERSIONS = ["v1", "v2"]
DEFAULT_VERSION = "v1"
# Config used by the older checkpoints, which store only the weights.
LEGACY_CONFIG = dict(embedding_dim=4, num_heads=2, num_layers=3, context_length=32)

model, tokenizer, model_status = None, None, "Not Loaded"
current_version = DEFAULT_VERSION


def trained_model_path(version):
    return f"{version}/master_model_trained.pth"


def load_model(custom_model_path, version=DEFAULT_VERSION):
    """Build the model from v1/ or v2/ code and load a checkpoint into it.

    Checkpoints written by train.py record their version and config; older
    checkpoints are a bare state_dict and use `version` + LEGACY_CONFIG.
    Returns (model, tokenizer, status, version).
    """
    try:
        path = custom_model_path if custom_model_path and os.path.exists(
            custom_model_path) else "v1/master_model.pt"
        checkpoint = torch.load(path, map_location=torch.device('cpu'))

        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            version = checkpoint.get("version", version)
            config = checkpoint["config"]
            state_dict = checkpoint["state_dict"]
        else:
            # bare state_dicts are the old v1 experiments; v2's layers differ
            config, state_dict, version = None, checkpoint, "v1"

        MasterModel = importlib.import_module(f"{version}.MasterModel").MasterModel
        MasterTokenizer = importlib.import_module(f"{version}.MasterTokenizer").MasterTokenizer

        tokenizer = MasterTokenizer(f"{version}/tokenizer.json")
        print(
            f"Tokenizer Loaded Successfully, vocab size: {len(tokenizer.vocab)}")
        if config is None:
            config = dict(LEGACY_CONFIG, vocab_size=len(tokenizer.vocab))

        model = MasterModel(**config, device="cpu")
        model.load_state_dict(state_dict)
        model.eval()
        print(f"Model Loaded Successfully from {path} ({version})")
        return model, tokenizer, f"Model Loaded Successfully ({version})", version
    except Exception as e:
        print(f"Failed to Load Model: {str(e)}")
        return None, None, "Model Loading Failed", version


try:
    model, tokenizer, model_status, current_version = load_model(
        trained_model_path(DEFAULT_VERSION), DEFAULT_VERSION)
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

def load_version(version):
    global model, tokenizer, model_status, current_version
    model, tokenizer, model_status, current_version = load_model(
        trained_model_path(version), version)
    return model_status


def load_model_from_url(url, version):
    global model, tokenizer, model_status, current_version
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
            
        model, tokenizer, model_status, current_version = load_model(temp_file, version)
        os.remove(temp_file)
        return model_status + " from URL."
    except Exception as e:
        return f"Failed to load model from URL: {str(e)}"

def load_model_from_file(file, version):
    global model, tokenizer, model_status, current_version
    try:
        if file is None:
            return "No file selected."

        # Gradio 5 passes a file path string; older versions passed a tempfile object.
        path = file if isinstance(file, str) else file.name
        model, tokenizer, model_status, current_version = load_model(path, version)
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

            version_select = gr.Radio(
                VERSIONS, value=DEFAULT_VERSION, label="Model Version",
                info="Loads the trained model of the selected version.")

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
            
            version_select.change(
                load_version,
                inputs=version_select,
                outputs=[status]
            )

            load_url_button.click(
                load_model_from_url,
                inputs=[custom_model_path, version_select],
                outputs=[status]
            )
        
            load_file_button.click(
                load_model_from_file,
                inputs=[model_file, version_select],
                outputs=[status] 
            )
            
if __name__ == "__main__":
    demo.launch(debug=True, share=True)
