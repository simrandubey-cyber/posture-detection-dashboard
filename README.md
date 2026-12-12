\# Industrial Worker Posture Detection Dashboard



An AI-powered computer vision system for monitoring industrial worker posture using video-based pose estimation and machine learning.



\## Project Overview



This project analyzes worker posture using front-view and side-view video streams. It combines pose estimation, keypoint analysis and machine-learning classification to identify posture patterns associated with good and poor working postures.



The project includes a Streamlit dashboard that allows users to upload videos, perform live camera-based detection, view prediction results and manage model-related functionality.



\## Key Features



\- \*\*Front-view posture analysis:\*\* Uses pose landmarks and a Logistic Regression classifier.

\- \*\*Side-view posture analysis:\*\* Uses YOLO11 pose estimation, spinal alignment analysis and a Random Forest classifier.

\- \*\*Live detection:\*\* Supports live camera processing through Streamlit WebRTC.

\- \*\*Video upload:\*\* Processes uploaded front-view and side-view videos.

\- \*\*Spinal alignment visualization:\*\* Displays a spinal curve overlay for side-view analysis.

\- \*\*Results dashboard:\*\* Displays posture prediction results and processed videos.

\- \*\*Camera handling:\*\* Includes threaded frame capture, reconnection handling and performance monitoring.



\## Technologies Used



| Category | Technologies |

|---|---|

| Programming | Python |

| Computer Vision | OpenCV, YOLO11 |

| Pose Estimation | YOLO11 Pose, MediaPipe |

| Machine Learning | Random Forest, Logistic Regression |

| Deep Learning | PyTorch |

| Dashboard | Streamlit |

| Live Streaming | Streamlit WebRTC |

| Model Management | Joblib |

| Video Processing | ImageIO FFmpeg |

| Development | Google Colab, Git, GitHub |



\## Project Structure



```text

posture-detection-dashboard/

│

├── dashboard/

│   ├── app.py

│   └── camera\_test.py

│

├── prediction/

│   ├── camera\_stream.py

│   ├── front\_live.py

│   ├── front\_prediction.py

│   ├── live\_webrtc.py

│   ├── live\_webrtc\_backup.py

│   ├── side\_live.py

│   └── side\_prediction.py

│

├── models/

│   ├── best.pt

│   ├── final\_integrated\_posture\_model.joblib

│   ├── front\_posture\_logistic\_regression.joblib

│   ├── posture\_model\_package.joblib

│   └── pose\_landmarker\_full.task

│

├── tests/

│

├── colab notebooks/

│

├── reports/

│   └── Generated video reports are stored here

│

├── .gitignore

├── FIX\_REPORT.md

└── README\_RUN.md

```



\## Installation and Setup



\### 1. Clone the repository



```bash

git clone https://github.com/simrandubey-cyber/posture-detection-dashboard.git

```



\### 2. Navigate to the project directory



```bash

cd posture-detection-dashboard

```



\### 3. Create a virtual environment



```bash

python -m venv .venv

```



\### 4. Activate the virtual environment



\*\*Windows PowerShell:\*\*



```powershell

.\\.venv\\Scripts\\Activate.ps1

```



\### 5. Install dependencies



```bash

python -m pip install --upgrade pip

```



```bash

pip install streamlit streamlit-webrtc ultralytics opencv-python mediapipe scikit-learn joblib imageio-ffmpeg numpy pandas av

```



PyTorch and its compatible dependencies are also required for model inference. Install a compatible build for your system if it is not installed automatically.



\## Running the Dashboard



Run the following command from the project root:



```bash

streamlit run dashboard/app.py

```



The dashboard will open in your default browser.



Allow camera permissions when using live detection.



\## Running Individual Modules



\*\*Side-view live detection:\*\*



```bash

python -m prediction.side\_live

```



\*\*Front-view live detection:\*\*



```bash

python -m prediction.front\_live

```



\## Testing



Run the regression tests:



```bash

python tests/test\_regression\_no\_camera.py

```



Test the side-camera pipeline:



```bash

python tests/test\_side\_camera\_capture.py --seconds 300

```



Test YOLO11 side-camera processing:



```bash

python tests/test\_side\_yolo.py --seconds 300

```



Test the complete WebRTC pipeline:



```bash

python tests/test\_webrtc\_pipeline.py --seconds 600

```



These tests cover camera capture, frame processing, prediction pipeline stability and error handling. Physical-camera behaviour should also be verified on the target machine.



\## Models



The repository includes the following model assets:



\- `best.pt` – YOLO11 pose estimation weights.

\- `posture\_model\_package.joblib` – Side-view posture classification package.

\- `front\_posture\_logistic\_regression.joblib` – Front-view classification model.

\- `final\_integrated\_posture\_model.joblib` – Integrated posture model.

\- `pose\_landmarker\_full.task` – MediaPipe pose landmark model.



\## Future Improvements



\- Improve detection performance under different lighting conditions.

\- Extend testing across different camera configurations.

\- Improve dashboard visualization and reporting.

\- Evaluate model generalization across different working environments.



\## Author



\*\*Simran Dubey\*\*



AI/ML | Computer Vision | Machine Learning



\## Repository



\[GitHub – Posture Detection Dashboard](https://github.com/simrandubey-cyber/posture-detection-dashboard)



