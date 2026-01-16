import json
from pathlib import Path
import benchmark_runner

def main():
    data_path = Path("benchmark_data.json")
    if not data_path.exists():
        print("benchmark_data.json not found.")
        return

    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print("Generating optimization...")
    img = benchmark_runner.generate_benchmark_visualization(data)
    
    if img:
        print("Updating HTML...")
        benchmark_runner.update_html_report(data, plot_img_src=img)
        print("Done.")
    else:
        print("Failed to generate image.")

if __name__ == "__main__":
    main()
