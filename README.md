# SafeWatch CV: Motion-Triggered Security and Face Monitoring System

## Project Description

SafeWatch CV is a real-time computer vision application built with Python and OpenCV. It monitors a room or entryway using a live webcam or recorded video, detects moving objects, tracks their movement paths, identifies human faces, and automatically saves timestamped snapshots when a person is detected.

## OpenCV Techniques Implemented

1. **Image Operations:** Resizing, grayscale conversion, Gaussian blur, and visual overlays.
2. **Image Segmentation:** MOG2 background subtraction, binary thresholding, morphological filtering, and contour extraction.
3. **Haar Cascade Classifier:** Real-time frontal face detection.
4. **Motion and Object Tracking:** Centroid-based tracking with unique IDs and movement trails.

## Setup Instructions

1. Clone the repository:
   ```bash
   git clone <your-repo-link>
   cd safewatch-cv
   ```
