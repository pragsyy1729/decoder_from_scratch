import gradio as gr
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# 1. Load your custom model and tokenizer
# Replace 'your-username/your-model-name' with your HF path
model_name = "pragsyy1729/decoder_shakespeare" # Placeholder
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

def generate_and_visualize(prompt, max_length=50):
    inputs = tokenizer(prompt, return_tensors="pt")
    
    # Get the model's prediction for the NEXT token
    with torch.no_grad():
        outputs = model(**inputs)
        next_token_logits = outputs.logits[:, -1, :]
        probs = F.softmax(next_token_logits, dim=-1)
        
        # Get top 5 candidates
        top_probs, top_indices = torch.topk(probs, 5)
        
    # Convert to a dictionary for the Gradio Label component
    top_k_dict = {
        tokenizer.decode([idx]): float(prob) 
        for prob, idx in zip(top_probs[0], top_indices[0])
    }
    
    # Generate the full sequence for the text output
    gen_tokens = model.generate(**inputs, max_new_tokens=max_length)
    full_text = tokenizer.decode(gen_tokens[0], skip_special_tokens=True)
    
    return full_text, top_k_dict

# 2. Build the Interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(f"# 🧠 Decoder Model: {model_name}")
    gr.Markdown("Type a prompt to see how the model completes the text and what tokens it considers next.")
    
    with gr.Row():
        with gr.Column():
            input_text = gr.Textbox(label="Input Prompt", placeholder="Once upon a time...")
            slider = gr.Slider(minimum=10, maximum=100, value=30, label="Max New Tokens")
            btn = gr.Button("Generate", variant="primary")
            
        with gr.Column():
            output_text = gr.Textbox(label="Generated Output")
            output_chart = gr.Label(label="Top 5 Next-Token Probabilities")

    btn.click(generate_and_visualize, inputs=[input_text, slider], outputs=[output_text, output_chart])

demo.launch()