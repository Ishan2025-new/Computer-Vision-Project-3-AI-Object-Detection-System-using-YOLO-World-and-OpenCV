# AI Object Detection System using YOLO-World and OpenCV

A real-time object detection system powered by **YOLO-World** (Ultralytics) and **OpenCV**, capable of detecting custom object classes through open-vocabulary detection.

## 🚀 Features

- **Open-Vocabulary Detection**: Detect custom object classes using natural language descriptions
- **Real-Time Processing**: Live webcam and video file inference with FPS display
- **YOLO-World v2**: Uses the latest YOLOv8s-worldv2 model for superior accuracy
- **Customizable Classes**: Define your own detection classes at runtime
- **Multiple Input Sources**: Supports webcam, video files, and video URLs
- **Confidence Threshold**: Adjustable detection confidence for fine-tuning
- **Visual Feedback**: Real-time FPS counter, object count, and bounding box annotations

## 📋 Requirements

- Python 3.8+
- CUDA-compatible GPU (recommended for better performance)

### Python Dependencies

```bash
pip install -r requirements.txt
```

**requirements.txt:**
```
ultralytics
opencv-python
opencv-contrib-python
torch
torchvision
notebook
ipywidgets
jupyterlab
```

## 📁 Project Structure

```
AI Object Detection System using Yolo-World and OpenCV/
├── object_detection.py       # Main detection script
├── requirements.txt          # Python dependencies
├── .gitignore               # Git ignore rules
├── weights/                 # Model weights directory
├── yolov8s-worldv2.pt      # YOLO-World v2 model (~25 MB)
└── car_drive_video.mp4      # Sample test video (~11 MB)
```

## 🔧 Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd "AI Object Detection System using Yolo-World and OpenCV"
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Linux/macOS
   .venv\Scripts\activate     # Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 🎯 Usage

### Basic Usage (Webcam)
```bash
python object_detection.py
```

### Using a Video File
```bash
python object_detection.py --source car_drive_video.mp4
```

### Using a Video URL
```bash
python object_detection.py --source "https://example.com/video.mp4"
```

### Adjust Confidence Threshold
```bash
python object_detection.py --source 0 --conf 0.5
```

### Command Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--source` | str | `"0"` | Webcam index (0, 1, 2...), video file path, or video URL |
| `--conf` | float | `0.25` | Confidence threshold for detections (0.0 - 1.0) |

## 🎮 Controls

| Key | Action |
|-----|--------|
| `Q` | Quit the application |

## 🔍 Default Detection Classes

The system comes pre-configured to detect:
- **Car**
- **Drinking Glass**
- **Glass**
- **Book** / **Books**
- **Pen**
- **Human Hand**

### Customizing Detection Classes

Edit the `custom_classes` list in `object_detection.py`:

```python
custom_classes = ["Car", "Drinking Glass", "Glass", "Book", "Books", "Pen", "Human Hand"]
# Change to your desired classes, e.g.:
# custom_classes = ["person", "dog", "cat", "bicycle", "traffic light"]
```

## 📊 Performance

- **Model**: YOLOv8s-worldv2 (small variant, ~25 MB)
- **Input Resolution**: Auto-scaled by Ultralytics
- **FPS**: Varies by hardware (typically 15-30 FPS on modern GPUs)

## 🛠 Technical Details

### How It Works

1. **Model Loading**: Loads YOLOv8s-worldv2 pretrained weights
2. **Class Encoding**: Converts custom class names to CLIP text embeddings
3. **Inference**: Runs real-time detection on each frame
4. **Visualization**: Draws bounding boxes, labels, FPS, and object count

### Key Components

- **`YOLOWorld`**: Ultralytics' open-vocabulary detection model
- **`set_classes()`**: Defines detection vocabulary using CLIP embeddings
- **`predict(stream=True)`**: Generator for memory-efficient frame processing
- **`result.plot()`**: Built-in annotation with bounding boxes and labels

## 🐛 Troubleshooting

### Model Not Found
Ensure `yolov8s-worldv2.pt` is in the project root. It will auto-download on first run if missing.

### Low FPS
- Reduce input resolution
- Use a smaller model variant
- Ensure GPU acceleration is working (`torch.cuda.is_available()`)

### Webcam Not Detected
- Try different indices: `--source 0`, `--source 1`, etc.
- Check webcam permissions

### CUDA Out of Memory
- Reduce batch size (not applicable for stream mode)
- Close other GPU applications
- Use CPU mode: `model.to('cpu')` before prediction

## 📚 References

- [Ultralytics YOLO-World](https://github.com/ultralytics/ultralytics)
- [YOLO-World Paper](https://arxiv.org/abs/2401.17270)
- [OpenCV Documentation](https://docs.opencv.org/)
- [PyTorch](https://pytorch.org/)

## 📄 License

This project is for educational and research purposes. YOLO-World model weights are subject to Ultralytics' license terms.

## 🤝 Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

---

**Built with ❤️ using YOLO-World and OpenCV**