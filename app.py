import os
import torch
from v1.MasterModel import MasterModel
from v1.MasterTokenizer import MasterTokenizer
import gradio as gr

model, tokenizer, model_status = None, None, "Not Loaded"

def load_model(custom_model_path):
    try:
        tokenizer = MasterTokenizer("v1/tokenizer.json")
        print(f"Tokenizer Loaded Successfully, vocab size: {len(tokenizer.vocab)}")
        context_length = 32
        vocab_size = len(tokenizer.vocab)
        embedding_dim = 4
        num_heads = 2
        num_layers = 3
        model = MasterModel(
            vocab_size=vocab_size, embedding_dim=embedding_dim, num_heads=num_heads, num_layers=num_layers, 
            context_length=context_length, device="cpu") 
        print("Model Loaded Successfully")

        if custom_model_path and os.path.exists(custom_model_path):
            model.load_state_dict(torch.load(custom_model_path, map_location=torch.device('cpu')))
        else:
            model.load_state_dict(torch.load("v1/master_model.pt", map_location=torch.device('cpu')))
              
        model.eval()
        return model, tokenizer, "Model Loaded Successfully"
    except Exception as e:
        print(f"Failed to Load Model: {str(e)}")
        return None, None, "Model Loading Failed"

try:
    model, tokenizer, model_status = load_model("v1/master_model_v3.pth")
except Exception as e:
    print(e)
    print("Model Loading Failed")
    model, tokenizer, model_status = None, None, "Model Loading Failed"

print(f"Model Status: {model_status}")

if model is not None:
    print("Model Loaded Successfully")

with gr.Blocks(title="Master Model Chat") as demo:
    gr.Markdown("# Master Model Chat")
    gr.Markdown("Chat with a custom transformer language model built from scratch.")

    # Simple chat interface
    with gr.Row():
        chatbot = gr.Chatbot(height=400, min_width=600, elem_id="chatbot")
        msg = gr.Textbox(label="Message", placeholder="Enter your message here...", lines=3, elem_id="msg")
        
        with gr.Row():
            submit = gr.Button("Send", variant="primary")
            clear = gr.Button("Clear")  

        max_new_tokens = gr.Slider(1, 30, value=20, step=1, label="Max New Tokens", 
                                   elem_id="slider", info="Maximum number of tokens to generate.")
        
        gr.Markdown("## Load Custom Model")        
        with gr.Row():
            custom_model_path = gr.Textbox(
                placeholder="Enter the url to your custom model....",
                label="Custom Model Path"
            )
            
            load_button = gr.Button("Load Model", variant="primary")

if __name__ == "__main__":
    demo.launch(debug=True, share=True)