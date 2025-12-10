# 🛠️ AI-Driven Tool Tracking and Verification System

## Project Overview

[cite_start]This project introduces a robust, vision-based solution for automated tool management in industrial environments, supporting Industry 4.0 automation goals]. [cite_start]It uses deep learning (YOLOv8) to monitor tool boards in real-time and instantly classify the status of each tool as **OK**, **MISPLACED**, or **MISSING**.

[cite_start]The system minimizes manual inspection, reduces human error, and provides immediate, actionable intelligence to staff via automated alerts and event logging.

## ✨ Key Features

* [cite_start]**Real-time Object Detection:** Uses the **YOLOv8** model for high-speed, accurate detection of mechanical hand tools and their designated slot regions.
* [cite_start]**Tool-Slot Verification Logic:** Implements a rule-based verification layer that uses the geometric center of the detected tool's bounding box to determine if it is correctly positioned within its predefined slot boundaries.
* [cite_start]**Status Classification:** Classifies the state of each tool slot as **OK**, **MISPLACED**, or **MISSING**.
* [cite_start]**Automated Alerting:** Generates real-time email notifications with an annotated image of the anomaly when a misplacement or missing tool is detected.
* [cite_start]**Web Interface & Logging:** Provides a GUI (built using Flask/React) for live video feed, status display, and digital event logging for traceability.
* [cite_start]**Performance:** Achieves high detection accuracy (**mAP@50 = 99.50%**) and maintains real-time operation (**20-25 FPS on CPU**).

## 🏗️ System Architecture

The system operates in a multi-stage pipeline:

1.  [cite_start]**Input:** A fixed camera captures tool board images using OpenCV.
2.  [cite_start]**Preprocessing:** Frames are resized to 640 * 640.
3.  [cite_start]**Detection (Backend):** The preprocessed frame is fed to the YOLOv8 model (which uses a CSPDarknet backbone and an Anchor-Free Head) to detect tools and slots.
4.  [cite_start]**Verification:** The post-processed bounding box coordinates are mapped against the **Slot Reference Database** using **center-inside-slot logic** to determine the tool status (OK/MISPLACED/MISSING).
5.  [cite_start]**Output:** Results are displayed in the GUI, and an **Email Alert** is triggered if an anomaly occurs.

## ⚙️ Prerequisites

To run this project, you need:

* [cite_start]Python (3.11 recommended) 
* [cite_start]A GPU-enabled system is recommended for higher performance (40+ FPS), though CPU operation is possible.
* [cite_start]A webcam or camera feed compatible with OpenCV.

## 📦 Installation and Setup

1.  **Clone the Repository:**
    ```bash
    git clone [https://github.com/Adithshajee/AI-Driven-Tool-Tracking.git](https://github.com/Adithshajee/AI-Driven-Tool-Tracking.git)
    cd AI-Driven-Tool-Tracking
    ```

2.  **Install Dependencies:**
    *Note: Your `requirements.txt` file (not provided) should list these, but based on the project documents, the main libraries are:*
    ```bash
    pip install torch torchvision ultralytics opencv-python numpy Flask
    ```

3.  **Model and Configuration Files:**
    * [cite_start]Ensure the trained model (`best.pt`) and reference configuration files (`labels_reference.txt`, `reference_all_correct.txt`) are present in the root directory.

4.  **Set up Email Alerts (Optional):**
    * [cite_start]The `app.py` or `verifier.py` contains the logic for SMTP/Email API setup. Configure the recipient email and server credentials in the application files to enable alerts.

## ▶️ How to Run the System

To start the real-time monitoring system, run the main application script (likely `app.py` if using a Flask backend):

```bash
python app.py
