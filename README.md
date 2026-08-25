# DriveGuard 🚗🛡️

### AI-Based Driver Impairment Detection System

DriveGuard is an AI-based driver safety system designed to detect potential driver impairment and help prevent unsafe driving.

The system combines **Machine Learning, Computer Vision, and real-time monitoring** to identify possible alcohol and drug impairment and provide alerts.

## 🚀 Features

* 🍺 **Alcohol Impairment Detection** using a trained Machine Learning model
* 👁️ **Drug Impairment Detection** using pupil analysis
* 🧠 **Memory Pattern Game** for cognitive-response testing
* 🔊 **Voice Alerts** for driver warnings
* 🎥 **Real-time Camera Processing**
* 🤖 Computer Vision and Machine Learning based detection

## 🛠️ Technologies Used

* Python
* OpenCV
* MediaPipe
* Scikit-learn
* NumPy
* Joblib
* Computer Vision
* Machine Learning

## 📂 Project Structure

```text
DriveGuard/
│
├── driveguard.py
├── drunk_model.joblib
├── drunk_model_BIASED_BACKUP.joblib
├── interlock.py
├── pattern_game.py
├── testcam.py
├── .gitignore
└── README.md
```

## ⚙️ How It Works

DriveGuard uses a combination of AI-based detection techniques:

1. The camera captures real-time information from the driver.
2. The trained ML model analyzes information related to alcohol impairment.
3. Computer vision techniques are used to analyze the driver's eyes and pupil behavior.
4. A cognitive memory-pattern game can be used as an additional impairment check.
5. If potential impairment is detected, the system provides an alert.
6. The interlock component can be used as part of the safety mechanism.

## ▶️ Installation

Clone the repository:

```bash
git clone https://github.com/spoorthis0209-bit/DriveGuard.git
```

Navigate to the project directory:

```bash
cd DriveGuard
```

Install the required Python libraries:

```bash
pip install opencv-python mediapipe scikit-learn numpy joblib
```

## ▶️ Running the Project

Run the main application:

```bash
python driveguard.py
```

Other components can be run individually depending on the required functionality.

## 🎯 Objective

The objective of DriveGuard is to explore how **Artificial Intelligence and Computer Vision can be used to improve road safety** by identifying signs of driver impairment in real time.

## 🔮 Future Improvements

* Improve model accuracy with a larger and more diverse dataset
* Add additional driver-monitoring features
* Improve real-time performance
* Integrate additional impairment detection methods
* Develop a graphical user interface
* Connect the system with vehicle safety/interlock mechanisms
* Deploy the system on an embedded or in-vehicle platform

## ⚠️ Disclaimer

DriveGuard is an academic/experimental project intended for research and educational purposes. It should not be considered a certified medical, legal, or automotive safety system.

## 👩‍💻 Author

**Spoorthi S**

GitHub: [@spoorthis0209-bit](https://github.com/spoorthis0209-bit)
