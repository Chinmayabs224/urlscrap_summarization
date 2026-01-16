
import os
import sys
import json
import time
import subprocess
import shutil
from pathlib import Path
from datetime import datetime
import torch
from transformers import pipeline
import matplotlib.pyplot as plt
import io
import base64
import numpy as np

# Configuration
URLS_TO_SCRAPE = [
    "https://www.nytimes.com/",
    "https://www.bbc.com/",
    "https://timesofindia.indiatimes.com/"
]
MAX_ARTICLES_PER_SITE = 5
OUTPUT_DIR = Path("benchmark_scraping_output")
BENCHMARK_DATA_FILE = "benchmark_data.json"
SCRAPER_SCRIPT = "ultimate_scraper_v2.py"

def run_scraper():
    """Run the existing scraper for each URL."""
    print("--- Starting Scraping Phase ---")
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)

    scraped_articles = []

    for url in URLS_TO_SCRAPE:
        print(f"Scraping: {url}...")
        # Create a session ID based on the domain to keep things organized
        domain = url.split('//')[-1].split('/')[0].replace('www.', '')
        session_id = f"session_{domain}_{int(time.time())}"
        session_path = OUTPUT_DIR / session_id
        
        # Determine python executable
        python_exe = sys.executable
        
        cmd = [
            python_exe,
            SCRAPER_SCRIPT,
            url,
            "--max-articles", str(MAX_ARTICLES_PER_SITE),
            "--output", str(session_path)
        ]
        
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"  ✓ Finished scraping {domain}")
            
            # Collect successfully scraped articles
            if session_path.exists():
                for article_dir in session_path.iterdir():
                    if article_dir.is_dir():
                        json_path = article_dir / "article.json"
                        if json_path.exists():
                            try:
                                with open(json_path, 'r', encoding='utf-8') as f:
                                    data = json.load(f)
                                    # Add source info and file path for later
                                    data['source_site'] = domain
                                    data['file_path'] = str(json_path)
                                    scraped_articles.append(data)
                            except Exception as e:
                                print(f"    Failed to read {json_path}: {e}")
                                
        except subprocess.CalledProcessError as e:
            print(f"  ✗ Failed to scrape {url}: {e}")
            
    return scraped_articles

def benchmark_models(articles):
    """Run BART and Pegasus on the collected articles."""
    print("\n--- Starting Benchmarking Phase ---")
    
    # Define models
    models_config = {
        "bart": "facebook/bart-large-cnn",
        "pegasus": "google/pegasus-cnn_dailymail"
    }
    
    results = {
        "timestamp": datetime.now().isoformat(),
        "models": list(models_config.keys()),
        "articles": []
    }
    
    device = 0 if torch.cuda.is_available() else -1
    print(f"Using device: {'GPU' if device == 0 else 'CPU'}")

    loaded_pipelines = {}

    # Load models first to not include loading time in processing time
    for name, model_id in models_config.items():
        print(f"Loading model: {model_id}...")
        try:
            loaded_pipelines[name] = pipeline("summarization", model=model_id, device=device)
        except Exception as e:
            print(f"Error loading {model_id}: {e}")
            return results

    print("\nProcessing articles...")
    total_articles = len(articles)
    
    for i, article in enumerate(articles):
        print(f"[{i+1}/{total_articles}] {article.get('title', 'Unknown')} ({article['source_site']})")
        
        content = article.get('content', '')
        if not content or len(content.split()) < 50:
            print("  Skipping (too short)")
            continue
            
        # Truncate content for model input limit (rough estimate)
        input_text = content[:4000] 
        
        article_result = {
            "title": article.get('title', 'Unknown'),
            "source": article['source_site'],
            "original_char_count": len(content),
            "original_word_count": len(content.split()),
            "url": article.get('url', ''),
            "model_outputs": {}
        }
        
        for model_name, summarizer in loaded_pipelines.items():
            start_time = time.time()
            try:
                # Generate summary
                summary_output = summarizer(input_text, max_length=150, min_length=40, do_sample=False)
                summary_text = summary_output[0]['summary_text']
                
                end_time = time.time()
                elapsed = end_time - start_time
                
                # Metrics Calculation
                summary_words = summary_text.split()
                source_words = content.split()
                
                # 1. Abstractiveness (Novel Bigrams)
                def get_bigrams(text_words):
                    return set(zip(text_words, text_words[1:]))
                
                summary_bigrams = get_bigrams(summary_words)
                source_bigrams = get_bigrams(source_words)
                novel_bigrams = summary_bigrams - source_bigrams
                novelty_score = len(novel_bigrams) / len(summary_bigrams) if summary_bigrams else 0
                
                # 2. Reading Ease (Simplified Flesch approximation)
                # 206.835 - 1.015(words/sentences) - 84.6(syllables/words)
                # Simplified: longer words = harder.
                avg_word_len = sum(len(w) for w in summary_words) / len(summary_words) if summary_words else 0
                reading_score = round(100 - (avg_word_len * 10), 2) # Rough proxy
                
                article_result["model_outputs"][model_name] = {
                    "summary": summary_text,
                    "time_taken": round(elapsed, 4),
                    "summary_char_count": len(summary_text),
                    "summary_word_count": len(summary_words),
                    "compression_ratio": round(len(summary_text) / len(content), 4),
                    "novelty_score": round(novelty_score * 100, 2), # Percentage
                    "words_per_sec": round(len(summary_words) / elapsed, 2)
                }
                print(f"  {model_name}: {round(elapsed, 2)}s | Novelty: {round(novelty_score*100)}%")
                
            except Exception as e:
                print(f"  {model_name} failed: {e}")
                article_result["model_outputs"][model_name] = {"error": str(e)}
        
        results["articles"].append(article_result)
        
    return results

def save_results(results):
    with open(BENCHMARK_DATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {BENCHMARK_DATA_FILE}")

def generate_benchmark_visualization(results):
    """Generates a matplotlib figure and returns it as a base64 string."""
    print("Generating visualization...")
    
    try:
        # Extract data
        models = results['models']
        metrics = ['time', 'compression', 'novelty', 'speed']
        
        # Initialize aggregators
        stats = {m: {met: [] for met in metrics} for m in models}
        
        for article in results['articles']:
            for model in models:
                output = article['model_outputs'].get(model, {})
                if 'error' not in output:
                    stats[model]['time'].append(output.get('time_taken', 0))
                    stats[model]['compression'].append(output.get('compression_ratio', 0))
                    stats[model]['novelty'].append(output.get('novelty_score', 0))
                    stats[model]['speed'].append(output.get('words_per_sec', 0))

        # Averages
        avgs = {m: {met: np.mean(stats[m][met]) if stats[m][met] else 0 for met in metrics} for m in models}
        
        # colors
        colors = ['#4f46e5', '#ec4899'] # Indigo, Pink
        
        # Plot
        plt.clf() # Clear any existing plots
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        fig.suptitle('Benchmark Performance Analysis (Python Generated)', fontsize=14, fontweight='bold')
        
        # 1. Processing Time
        ax = axes[0, 0]
        ax.bar(models, [avgs[m]['time'] for m in models], color=colors, alpha=0.8, width=0.6)
        ax.set_title('Avg Processing Time')
        ax.set_ylabel('Seconds')
        ax.grid(axis='y', alpha=0.3)
        
        # 2. Compression Ratio
        ax = axes[0, 1]
        ax.bar(models, [avgs[m]['compression'] for m in models], color=colors, alpha=0.8, width=0.6)
        ax.set_title('Avg Compression Ratio')
        ax.set_ylabel('Ratio')
        ax.grid(axis='y', alpha=0.3)
        
        # 3. Novelty Score
        ax = axes[1, 0]
        ax.bar(models, [avgs[m]['novelty'] for m in models], color=colors, alpha=0.8, width=0.6)
        ax.set_title('Avg Novelty Score (%)')
        ax.set_ylabel('Percentage')
        ax.grid(axis='y', alpha=0.3)
        
        # 4. Speed
        ax = axes[1, 1]
        ax.bar(models, [avgs[m]['speed'] for m in models], color=colors, alpha=0.8, width=0.6)
        ax.set_title('Avg Generation Speed')
        ax.set_ylabel('Words/Sec')
        ax.grid(axis='y', alpha=0.3)
        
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

def update_html_report(results, plot_img_src=None):
    """Injects the latest JSON data and Python visualization directly into the HTML file."""
    html_path = Path("benchmark_report.html")
    if not html_path.exists():
        print("Warning: benchmark_report.html not found. Skipping HTML update.")
        return

    try:
        with open(html_path, 'r', encoding='utf-8') as f:
            content = f.read()

        import re
        # 1. Update JSON Data
        new_js_data = f"const data = {json.dumps(results, indent=4)};"
        
        # Robust regex for removing existing data block
        pattern_data = r"const data = \{[\s\S]*?\};"
        
        if re.search(pattern_data, content):
            content = re.sub(pattern_data, lambda m: new_js_data, content, count=1)
            print("✓ Updated JSON data in HTML.")
        else:
            print("Warning: Could not find 'const data = {...};' block in HTML.")

        # 2. Update Python Plot Image
        if plot_img_src:
            # Find the img tag with id="python-plot-img" and replace its src
            # We also make sure it is visible (remove display: none if present, or add style="display: block;")
            
            # This regex looks for: <img id="python-plot-img" [attributes] src="..." [attributes] >
            # It's tricky with regex. A simpler approach is replacing the specific placeholder line we added or searching by ID.
            # Let's search by ID and replace the 'src="..."' part.
            
            pattern_img = r'(<img[^>]*id="python-plot-img"[^>]*?)src="[^"]*"([\s\S]*?>)'
            
            # Helper to reconstruct the tag
            def replacer(match):
                # match.group(1) is everything before src
                # match.group(2) is everything after src
                # We also assume we want to ensure it is displayed.
                part1 = match.group(1)
                part2 = match.group(2)
                
                # If style="display: none;" exists in part1 or part2, replace it.
                # Actually, simplest is to just output a clean tag if we can, but preserving other classes is good.
                # Let's just swap the src.
                
                new_tag = f'{part1}src="{plot_img_src}"{part2}'
                
                # Check if we need to show it
                if 'style="display: none;"' in new_tag:
                    new_tag = new_tag.replace('style="display: none;"', 'style="display: block;"')
                elif 'style="display: block;"' not in new_tag:
                    # Add style if not present style attribute? 
                    # If style is there but not display: none, we are good.
                    pass
                    
                return new_tag

            if re.search(pattern_img, content):
                content = re.sub(pattern_img, replacer, content, count=1)
                print("✓ Updated Python plot in HTML.")
            else:
                print("Warning: Could not find img with id='python-plot-img' in HTML.")

        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(content)
            
    except Exception as e:
        print(f"Failed to update HTML report: {e}")

def main():
    if not os.path.exists(SCRAPER_SCRIPT):
        print(f"Error: {SCRAPER_SCRIPT} not found in current directory.")
        return

    # 1. Scrape
    articles = run_scraper()
    print(f"\nTotal articles collected: {len(articles)}")
    
    if not articles:
        print("No articles found. Check scraping output or website blocks.")
        return

    # 2. Benchmark
    benchmark_data = benchmark_models(articles)
    
    # 3. Save JSON
    save_results(benchmark_data)
    
    # 4. Generate Python Visualization
    plot_img = generate_benchmark_visualization(benchmark_data)
    
    # 5. Update HTML
    update_html_report(benchmark_data, plot_img_src=plot_img)
    
    print("Run `benchmark_report.html` to view results.")

if __name__ == "__main__":
    main()
