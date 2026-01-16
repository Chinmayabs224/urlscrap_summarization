# Main Code Snippets for Report

## 1. Proven Image Scraping Pipeline
**File:** `ultimate_scraper_v2.py`
**Description:** This function implements the multi-stage strategy for finding the best image for an article, attempting Trafilatura, Newspaper3k, and BeautifulSoup methods in sequence.

```python
def scrape_article_images(self, url: str) -> Optional[Dict[str, any]]:
    """PROVEN image scraping method from IMAGE folder."""
    all_images = []
    
    # Method 1: Trafilatura (prioritize main images)
    images = self.extract_images_trafilatura(url)
    all_images.extend(images)
    
    # Method 2: Newspaper3k (if no high-quality image found yet)
    best_score = max([img['score'] for img in all_images], default=0)
    if best_score < 80:
        images = self.extract_images_newspaper(url)
        all_images.extend(images)
    
    # Method 3: BeautifulSoup with meta tags (only if still no good image)
    best_score = max([img['score'] for img in all_images], default=0)
    if best_score < 70:
        images = self.extract_images_beautifulsoup(url)
        all_images.extend(images)
    
    if not all_images:
        self.logger.warning(f"No images found for {url}")
        return None
    
    # Remove duplicates while preserving highest score
    seen_urls = {}
    for img in all_images:
        img_url = img['url']
        if img_url not in seen_urls or img['score'] > seen_urls[img_url]['score']:
            seen_urls[img_url] = img
    
    unique_images = list(seen_urls.values())
    unique_images.sort(key=lambda x: x['score'], reverse=True)
    
    # Find the first image that passes validation
    MIN_ACCEPTABLE_SCORE = 40
    
    for img_data in unique_images:
        if img_data['score'] >= MIN_ACCEPTABLE_SCORE and self.validate_image_size(img_data['url']):
            self.logger.info(f"Selected best image: {img_data['url']} (score: {img_data['score']}, source: {img_data['source']})")
            return img_data
    
    return None
```

## 2. Web Server Scraping Endpoint
**File:** `web_server_local.py`
**Description:** Handles the API request to start a scraping job, initializing the `LocalScrapingJob` class and managing global state.

```python
@app.route('/start_scraping', methods=['POST'])
def start_scraping():
    """Start a new scraping job"""
    global scraping_active, current_job, all_logs, scraping_stats
    
    logger.info(f"Received scraping request: {request.method} {request.path}")
    
    if scraping_active:
        return jsonify({'error': 'Scraping already in progress'}), 400
    
    try:
        data = request.get_json()
        url = data.get('url')
        max_articles = data.get('maxArticles', 10)
        
        if not url:
            return jsonify({'error': 'URL is required'}), 400
        
        # Reset global state
        all_logs = []
        scraping_stats = {
            'articlesFound': 0, 'articlesSaved': 0, 'imagesFound': 0,
            'progress': 0, 'completed': False, 'sessionId': None
        }
        
        # Create and start job
        current_job = LocalScrapingJob(url, max_articles)
        current_job.start()
        scraping_active = True
        
        return jsonify({
            'message': 'Scraping started successfully',
            'sessionId': current_job.session_id
        })
        
    except Exception as e:
        error_msg = f"Error starting scraping: {str(e)}"
        add_log(error_msg, "error")
        return jsonify({'error': error_msg}), 500
```

## 3. Model Benchmarking Logic
**File:** `benchmark_runner.py`
**Description:** Iterates through collected articles and generates summaries using both BART and Pegasus models, capturing performance metrics.

```python
def benchmark_models(articles):
    """Run BART and Pegasus on the collected articles."""
    # Define models
    models_config = {
        "bart": "facebook/bart-large-cnn",
        "pegasus": "google/pegasus-cnn_dailymail"
    }
    
    # Load pipelines... (omitted for brevity)
    
    for i, article in enumerate(articles):
        # ... (setup)
        
        for model_name, summarizer in loaded_pipelines.items():
            start_time = time.time()
            try:
                # Generate summary
                summary_output = summarizer(input_text, max_length=150, min_length=40, do_sample=False)
                summary_text = summary_output[0]['summary_text']
                
                # Metrics Calculation
                elapsed = time.time() - start_time
                summary_words = summary_text.split()
                
                # Novelty & Reading Ease calculations...
                
                article_result["model_outputs"][model_name] = {
                    "summary": summary_text,
                    "time_taken": round(elapsed, 4),
                    "summary_word_count": len(summary_words),
                    "compression_ratio": round(len(summary_text) / len(content), 4),
                    "novelty_score": round(novelty_score * 100, 2),
                    "words_per_sec": round(len(summary_words) / elapsed, 2)
                }
                
            except Exception as e:
                article_result["model_outputs"][model_name] = {"error": str(e)}
        
        results["articles"].append(article_result)
        
    return results
```

## 4. Benchmark Visualization
**File:** `benchmark_runner.py`
**Description:** Generates a comparative performance visualization using Matplotlib and returns it as a base64 string for embedding in the HTML report.

```python
def generate_benchmark_visualization(results):
    """Generates a matplotlib figure and returns it as a base64 string."""
    try:
        models = results['models']
        metrics = ['time', 'compression', 'novelty', 'speed']
        
        # ... (Data Aggregation)
        
        # Plot
        plt.clf()
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        fig.suptitle('Benchmark Performance Analysis (Python Generated)', fontsize=14, fontweight='bold')
        
        # 1. Processing Time
        ax = axes[0, 0]
        ax.bar(models, [avgs[m]['time'] for m in models], color=['#4f46e5', '#ec4899'], alpha=0.8, width=0.6)
        ax.set_title('Avg Processing Time')
        
        # ... (Other subplots: Compression, Novelty, Speed)
        
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        
        # Save to base64
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100)
        plt.close(fig)
        buf.seek(0)
        img_str = base64.b64encode(buf.read()).decode('utf-8')
        return f"data:image/png;base64,{img_str}"
        
    except Exception as e:
        print(f"Visualization generation failed: {e}")
        return None
```
