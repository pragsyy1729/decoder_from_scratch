---
title: Decoder Shakespeare App
emoji: 🌍
colorFrom: indigo
colorTo: red
sdk: gradio
sdk_version: 6.1.0
app_file: app.py
pinned: false
license: mit
---

# Decoder Shakespeare App

A Gradio web application that demonstrates a custom decoder language model trained on Shakespeare's works. The app allows users to input text prompts and generates Shakespearean-style continuations while visualizing the model's next-token predictions.

## Features

- **Text Generation**: Input a prompt and generate Shakespeare-inspired text continuations
- **Token Probability Visualization**: See the top 5 most likely next tokens with their probabilities
- **Interactive Interface**: Built with Gradio for easy web-based interaction
- **Custom Model**: Uses a fine-tuned GPT-2 model trained on Shakespeare texts

## Model

The application uses a custom model `pragsyy1729/decoder_shakespeare` hosted on Hugging Face, which is a GPT-2 model fine-tuned on Shakespeare's complete works.

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd decoder_shakespeare_app
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

Or if using the pyproject.toml:
```bash
pip install .
```

## Usage

Run the application locally:

```bash
python app.py
```

The app will launch in your browser at `http://localhost:7860`.


## Sample Output

Here is a glimpse of how the tool looks
![Demo Screenshot](demo_screenshot.png)

## Deployment

This app is configured for deployment on Hugging Face Spaces. Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

## Dependencies

- gradio >= 6.1.0
- torch >= 2.9.1
- transformers >= 4.57.3

## License

MIT License