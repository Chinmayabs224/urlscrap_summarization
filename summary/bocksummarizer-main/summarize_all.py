
import json
import os
import logging
from transformers import pipeline

logger = logging.getLogger(__name__)

# Cache pipelines to avoid reloading
_summarizer = None
_captioner = None

def _get_summarizer(model_name):
    global _summarizer
    if _summarizer is None:
        logger.info(f"Loading summarization model: {model_name}")
        _summarizer = pipeline("summarization", model=model_name)
    return _summarizer

def _get_captioner(model_name):
    global _captioner
    if _captioner is None:
        logger.info(f"Loading image captioning model: {model_name}")
        _captioner = pipeline("image-to-text", model=model_name)
    return _captioner

def _load_text_from_json(json_path):
    """Load text content from article.json"""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            # Try different fields where content might be stored
            content = data.get('content') or data.get('text') or data.get('main_text')
            return content
    except Exception as e:
        logger.error(f"Error loading text from {json_path}: {e}")
        return None

def summarize_text_content(text, model_name="facebook/bart-large-cnn"):
    """Summarize text using HuggingFace pipeline"""
    if not text:
        return ""
    
    try:
        summarizer = _get_summarizer(model_name)
        # Basic handling for long text
        if len(text) > 4000:
            text = text[:4000]
            
        result = summarizer(text, max_length=130, min_length=30, do_sample=False, truncation=True)
        if result and len(result) > 0:
            return result[0].get('summary_text', '')
        return ""
    except Exception as e:
        logger.error(f"Error summarizing text: {e}")
        return f"Error gathering summary: {str(e)}"

def caption_image(image_path, model_name="nlpconnect/vit-gpt2-image-captioning"):
    """Caption image using HuggingFace pipeline"""
    try:
        captioner = _get_captioner(model_name)
        result = captioner(image_path)
        if result and len(result) > 0:
            return result[0].get('generated_text', '')
        return ""
    except Exception as e:
        logger.error(f"Error captioning image: {e}")
        return f"Error generating caption: {str(e)}"

def _derive_text_output_key(filename):
    return f"summary_{filename}"

def _derive_image_output_key(filename):
    return f"caption_{filename}"
