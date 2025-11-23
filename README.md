# Traffic Analytics Project using YOLOv8 and SORT Tracker

![Sample Lane Output 1](assets/lane_detection_output.jpg)
*Traffic Surveillance and Analysis.*

Welcome to the Traffic Analytics Project, a comprehensive computer vision solution for monitoring and analyzing vehicular traffic. This project leverages YOLOv8 for real-time object detection and the SORT algorithm for efficient multi-object tracking. It provides two distinct use-case scripts to address different levels of traffic analysis.

## Project Overview
This project contains **two scripts**, each serving a unique use-case in traffic analytics:

### 1. Basic Traffic Analytics

![Sample Traffice Surveillance Basic](assets/basic.gif)

*Basic Traffic Surveillance and Analysis.*

**Purpose:**
This script is designed for straightforward traffic monitoring:
- Detects vehicles, including **cars and buses** (both grouped under 'cars').
- Tracks vehicles across frames using the SORT algorithm.
- Estimates pseudo-speed based on frame-to-frame pixel movement.
- Displays a live lane-based dashboard with vehicle counts.
- Generates a video output with real-time visual overlays.

**Key Features:**
- Lane-specific vehicle counting (left and right lanes).
- Unique vehicle identification to prevent double counting.
- Pulsing gradient bounding boxes for tracked vehicles.
- Pseudo-speed estimation for each vehicle.
- Simple, clear dashboard visualization for quick insights.

**Usage:**
```bash
python traffic_analytics_basic.py
```
- **Input video:** `traffic.mp4`
- **Output video:** `traffic_analytics_output.mp4`

**Customization:**
- Modify lane polygons using `left_pts` and `right_pts` to match your video setup.
- Adjust vehicle classes if required.

### 2. Advanced Traffic Analytics

![Sample Traffic Surveillance](assets/traffic_demo.gif)

*Advance Traffic Surveillance and Analysis.*

**Purpose:**
This script offers a detailed, professional-grade traffic analysis:
- Detects and tracks **cars, buses, and trucks** individually.
- Computes cumulative counts and generates trend lines for each vehicle type.
- Provides a rich live dashboard with lane distribution bars, line graphs, and per-category statistics.
- Estimates pseudo-speed for each tracked vehicle.
- Produces a polished output video with all overlays included.

**Key Features:**
- Lane-based classification for precise traffic monitoring.
- Separate counting for cars, buses, and trucks.
- Pulsing gradient bounding boxes with unique track IDs.
- Trend line graphs showing per-frame traffic evolution.
- Cumulative per-frame vehicle counts for in-depth analysis.
- Fully customizable dashboard layout and visual elements.

**Usage:**
```bash
python traffic_analytics_advanced.py
```
- **Input video:** `traffic.mp4`
- **Output video:** `traffic_analytics_output.mp4`

**Customization:**
- Adjust lane polygons via `left_pts` and `right_pts`.
- Modify YOLO class IDs and `cls_map` for additional vehicle types.
- Fine-tune dashboard colors, graph sizes, and layout for your presentation needs.

## Requirements
All required Python libraries are listed in `requirements.txt` and can be installed via:
```bash
pip install -r requirements.txt
```

## Notes
- Speed estimation is a pseudo metric calculated in pixels/frame for visual insights.
- Video display (`cv2.imshow`) is optional; press `q` to exit early.
- Suitable for educational, research, and traffic monitoring demonstrations.

## Project Structure
```
traffic-analytics/
│
├── assets/                     # Images, demo GIFs, and other visual resources
│   ├── lane_detection_output.png
│   ├── basic.png
│   ├── advance.png
│   └── traffic_demo.gif
│
├── outputs/                    # Generated videos and results
│   └── traffic_analytics_output.mp4
│
├── object_tracking_library/    # Library for tracking Vehicles
│   └── sort.py                 # [Sort Library](https://github.com/abewley/sort)
│
├── traffic_analytics_basic.py   # Basic traffic analytics script
├── traffic_analytics_advanced.py # Advanced traffic analytics script
├── traffic.mp4                  # Input video (example file)
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

## Author
**Name:** Awais Ahmad  
**Email:** awaisahmadd555@gmail.com

## License
This project is open-source and free to use for learning and experimentation.

## Acknowledgments
- [SORT Tracking Algorithm](https://github.com/abewley/sort) for multi-object tracking.
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) for object detection.
- [OpenCV](https://opencv.org/) for computer vision and video processing utilities.

