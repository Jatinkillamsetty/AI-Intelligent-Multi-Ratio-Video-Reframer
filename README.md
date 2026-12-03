# Intelligent Multi-Ratio Video Reframer

AI-powered video reframing system that converts landscape (`16:9`) videos into vertical (`9:16`), portrait (`4:5`), and square (`1:1`) formats while keeping important speakers, faces, people, and actions framed smoothly with synchronized audio.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full architecture and design breakdown.

## Quick Start

```bash
# 1. Download pretrained MediaPipe models (YOLOv8n weights are in models/)
python3 scripts/download_models.py

# 2. Generate a multi-shot 16:9 demo video with audio (optional)
python3 scripts/generate_synthetic_tests.py

# 3. Run CLI reframing + benchmark across all three formats
python3 main.py outputs/demo_inputs/multi_shot_demo.mp4 -r all -o outputs/demo_runs

# 4. Launch Streamlit UI
streamlit run app.py

# 5. Run test suite
pytest -v
```
