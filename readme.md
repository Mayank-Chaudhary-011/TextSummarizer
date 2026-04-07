# Text Summarizer

This is a minor project based on Natural Language Processing. The application summarizes long text into shorter, meaningful content using a Transformer-based model.

## Overview

The project uses the T5-small pre-trained model for text summarization. It is built as a simple web application and allows users to input text and get a summarized version as output.

## Technologies Used

- Python
- Transformers library
- T5Tokenizer
- T5ForConditionalGeneration
- Trainer
- TrainingArguments
- HTML
- CSS
- JavaScript
- VS Code

## Model Details

- Pre-trained model: T5-small
- Tokenizer: T5Tokenizer
- Model class: T5ForConditionalGeneration
- The model is used for generating summaries based on input text.

## Data Processing

- Input text is cleaned before passing to the model
- Unnecessary characters and noise are removed
- Text is formatted properly for better summarization

## How It Works

1. User enters text in the web interface
2. Text is preprocessed and cleaned
3. The processed text is passed to the T5 model
4. The model generates a summary
5. The summary is displayed to the user

## Limitations

- Works best on short to medium length text
- Performance depends on T5-small model capabilities
- Not ideal for complex or unstructured text like conversations

## Future Improvements

- Use larger models like T5-base or BART
- Improve summarization quality
- Enhance UI
