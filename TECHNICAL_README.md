# scrapy spi - Technical Documentation & Study

This document serves as both a technical deep dive into the **scrapy spi** system and a report on the comparative study of local AI summarization models. It is designed for developers and data scientists interested in the intersection of web scraping and NLP benchmarking.

## 1. Focus: Comparative Study (BART vs. PEGASUS)

The core scientific contribution of this project is a benchmarking suite designed to evaluate Transformer-based summarization models in a CPU-constrained, local environment. We integrated **BART** and **PEGASUS** into our pipeline to measure their real-world performance on scraped news articles.

### 1.1 Models Evaluated
1.  **BART (`facebook/bart-large-cnn`)**: 
    *   **Architecture**: Denoising autoencoder (BERT encoder + GPT decoder).
    *   **Training**: Pre-trained on CNN/DailyMail.
    *   **Characteristics**: Known for high ROUGE scores and factual consistency.
2.  **PEGASUS (`google/pegasus-cnn_dailymail`)**: 
    *   **Architecture**: Transformer optimized for abstractive summarization.
    *   **Training**: Pre-trained with "Gap Sentences Generation".
    *   **Characteristics**: Known for human-like fluency and higher abstractiveness.

### 1.2 Performance Metrics
Data collected via `benchmark_runner.py` includes:

*   **Novelty Score (Abstractiveness)**: The percentage of bigrams (two-word pairs) in the summary that **do not** appear in the source text.
    *   *Significance*: High novelty = true abstraction (rewriting). Low novelty = extraction (copy-pasting).
*   **Inference Speed (Words/Sec)**: Rate of token generation.
*   **Processing Time**: End-to-end latency per article.
*   **Compression Ratio**: Length of summary divided by length of source.

### 1.3 Key Findings
Analysis of our `benchmark_data.json` reveals clear distinctions:

| Feature | BART (facebook/bart-large-cnn) | PEGASUS (google/pegasus-cnn_dailymail) |
| :--- | :--- | :--- |
| **Speed** | **Faster** (~1.6 - 1.8 words/sec) | **Slower** (~0.8 - 1.3 words/sec) |
| **Latency** | ~25-30s per article (CPU) | ~40-50s per article (CPU) |
| **Abstractiveness** | Moderate (~12-30% Novelty) | **High** (~20-60% Novelty) |
| **Style** | Concise, faithful to source sentence structure | More creative, better at fusing disparate sentences |

**Conclusion:**
*   **Use BART** for production environments where speed and factual rigidity are paramount.
*   **Use PEGASUS** for research or offline tasks where "human-like" rewriting is preferred over raw performance.

## 2. System Architecture

The system supporting this study operates as a locally hosted web application with three distinct layers:

1.  **Orchestration Layer (`web_server_local.py`)**: A Flask-based REST API that manages the lifecycle of long-running tasks.
2.  **Data Acquisition Layer (`ultimate_scraper_v2.py`)**: A hybrid scraping engine combining `Scrapy` for crawling and `Trafilatura` for clean text extraction to feed the models.
3.  **Intelligence Layer (`benchmark_runner.py`)**: The dedicated benchmarking script that runs the models and generates the metrics discussed above.

### Architecture Diagram

```mermaid
graph TD
    User[User Interface] <--> WebServer[Flask Web Server]
    
    subgraph "Data Acquisition"
        WebServer -->|Spawns| Scraper[ultimate_scraper_v2.py]
        Scraper -->|Saves| RawData[scraping_output/]
    end
    
    subgraph "Benchmarking Engine"
        WebServer -->|Triggers| Benchmark[benchmark_runner.py]
        Benchmark -->|Loads| Models[HuggingFace Models]
        Benchmark -->|Reads| RawData
        Benchmark -->|Generates| Stats[benchmark_data.json]
        Benchmark -->|Visualizes| CSV/Plots[benchmark_report.html]
    end
```

## 3. Summarization & Benchmarking Engine

The `benchmark_runner.py` module is the heart of the comparative study.

*   **Pipeline Initialization**: It loads both `bart-large-cnn` and `pegasus-cnn_dailymail` pipelines into memory (or typically one at a time to save RAM).
*   **Tokenization Limits**: It automatically truncates articles to 1024 tokens (for BART) or similar limits to prevent OOM errors.
*   **Metric Calculation Logic**:
    ```python
    # Novelty Score Calculation Snippet
    summary_bigrams = set(zip(summary_words, summary_words[1:]))
    source_bigrams = set(zip(source_words, source_words[1:]))
    novel_bigrams = summary_bigrams - source_bigrams
    novelty_score = len(novel_bigrams) / len(summary_bigrams)
    ```
*   **Visualization**: It uses `matplotlib` to generate static comparative charts (Speed vs. Model, Abstractiveness vs. Model) which are embedded into reports.

## 4. Scraping Components

To ensure fair benchmarking, we need high-quality, clean text.

### 4.1 Scraping Engine (`ultimate_scraper_v2.py`)
*   **ProvenHomepageSpider**: Starts at a news homepage to find fresh links.
*   **ProvenScrapyArticleExtractor**: Uses `trafilatura` to strip boilerplate (ads, navigation) so the AI models receive only the relevant article text. This is crucial for accurate summarization.

### 4.2 data Flow
1.  **Raw**: `scraping_output/session_{id}/{article}/article.json`
2.  **Processed**: `benchmark_data.json` (The aggregated log of all model runs)

## 5. Implementation Details

### Threading vs. Subprocessing
*   **Scraping**: Done via `subprocess` to isolate the complex Scrapy event loop.
*   **Benchmarking**: Can be run as a standalone script or triggered via the web UI. It is CPU-intensive and blocks the thread it runs on.

### AI Model Caching
Models are downloaded to `~/.cache/huggingface` by default. The first run requires internet access and significant disk space (~2GB per model).

## 6. Modifying & Extending

### Adding a New Model (e.g., T5)
1.  Open `benchmark_runner.py`.
2.  Add the model key to the configuration dictionary:
    ```python
    models_config = {
        "bart": "facebook/bart-large-cnn",
        "pegasus": "google/pegasus-cnn_dailymail",
        "t5": "t5-base" # Add this
    }
    ```
3.  The script's loop will automatically pick it up, run inference, and add it to the plots.

### Customizing Metrics
*   To add ROUGE scores, install `rouge-score` via pip and integrate it into the `benchmark_models` function in `benchmark_runner.py`.

## 7. Troubleshooting Development

*   **Memory Issues**: Running PEGASUS on a machine with <8GB RAM may cause swapping. Reduce `max_length` in the pipeline call.
*   **Slow Performance**: This is expected on CPU. For faster results, ensure `torch` is installed with CUDA support and a compatible GPU is available.
