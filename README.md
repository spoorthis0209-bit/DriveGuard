# DriveGuard 

### AI-Based Driver Impairment Detection System

DriveGuard is an AI-based driver safety system designed to detect potential driver impairment and help prevent unsafe driving.

The system combines **Machine Learning, Computer Vision, and real-time monitoring** to identify possible alcohol and drug impairment and provide alerts.

##  Features

*  Alcohol Impairment Detection** using a trained Machine Learning model
*  Drug Impairment Detection** using pupil analysis
*  Memory Pattern Game** for cognitive-response testing
*  Voice Alerts** for driver warnings
*  Real-time Camera Processing**
*  Computer Vision and Machine Learning based detection

##  Technologies Used

* Python
* OpenCV
* MediaPipe
* Scikit-learn
* NumPy
* Joblib
* Computer Vision
* Machine Learning

##  Project Structure

```text
DriveGuard/
├── app.py               web UI (Flask): form, live check, result card
├── runner.py            runs one check for the web UI
├── driveguard_full.py   full check: camera, then a matching game, then a verdict
├── driveguard.py        continuous live monitor with voice alerts
├── driveguard_ui.py     desktop UI (Tkinter)
├── drug_check.py        pupil screening on its own
├── interlock.py         interlock prototype
├── pattern_game.py      memory pattern game
├── testcam.py           webcam test
├── drunk_model.joblib   trained classifier
├── drunk_model_BIASED_BACKUP.joblib   earlier model, kept for comparison only
└── requirements.txt
```

##  How It Works

DriveGuard uses a combination of AI-based detection techniques:

1. The camera captures real-time information from the driver.
2. The trained ML model analyzes information related to alcohol impairment.
3. Computer vision techniques are used to analyze the driver's eyes and pupil behavior.
4. A cognitive memory-pattern game can be used as an additional impairment check.
5. If potential impairment is detected, the system provides an alert.
6. The interlock component can be used as part of the safety mechanism.

##  Installation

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
pip install -r requirements.txt
```

## Running the Project

Web version, then open http://127.0.0.1:5000:

```bash
python app.py
```

Live camera monitor:

```bash
python driveguard.py
```

Other components can be run individually depending on the required functionality.

## Model and limits

* `drunk_model.joblib` is a scikit-learn pipeline (StandardScaler + Logistic Regression) on normalized MediaPipe face landmarks.
* Drowsiness uses eye closure (EAR / PERCLOS) and yawning (MAR). Drug screening is a pupil-size rule, not a trained model.
* This is a research prototype. It is not a medical or legal test of impairment.
* Checks are saved only on your computer, in `results.csv`, which Git ignores.

##  Objective

The objective of DriveGuard is to explore how **Artificial Intelligence and Computer Vision can be used to improve road safety** by identifying signs of driver impairment in real time.

##  Future Improvements

* Improve model accuracy with a larger and more diverse dataset
* Add additional driver-monitoring features
* Improve real-time performance
* Integrate additional impairment detection methods
* Connect the system with vehicle safety/interlock mechanisms
* Deploy the system on an embedded or in-vehicle platform


## 👩‍💻 Author

**Spoorthi S**

GitHub: [@spoorthis0209-bit](https://github.com/spoorthis0209-bit)
