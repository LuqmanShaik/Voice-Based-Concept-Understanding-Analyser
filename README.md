# Voice-Based Concept Understanding Analyser (VBCUA) 🎙️

Welcome to your internship project web application! This application evaluates how well users understand and explain conceptual topics through speech. It runs speech-to-text transcription, runs semantic similarity evaluation against expert reference models, calculates filler words and speech pause ratios, and compiles downloadable PDF reports.

Below is the **absolute beginner's guide** to installing and running this application on a Windows machine from zero knowledge.

https://voice-based-concept-understanding-analyser-jkkypeujqdtjnb9qtbq.streamlit.app/

---

## 🛠️ Step-by-Step Installation Guide (From Scratch)

Follow these steps exactly to get the application running on your Windows computer.

### Step 1: Install Python (The programming language)
1. Go to the official website: [https://www.python.org/downloads/](https://www.python.org/downloads/)
2. Click the yellow button that says **Download Python (version 3.10, 3.11, or 3.12 is recommended)**.
3. Once the installer downloads, double-click to open it.
4. **CRITICAL STEP**: At the bottom of the installation window, check the box that says **"Add python.exe to PATH"** (this is extremely important so your system knows where Python is).
5. Click **Install Now** and wait for it to complete.

### Step 2: Open Command Prompt (Terminal)
1. Press the **Windows Key** on your keyboard, type **`cmd`**, and press **Enter**. A black window (Command Prompt) will open.
2. Verify Python is installed correctly by typing this command and pressing Enter:
   ```cmd
   python --version
   ```
   It should print something like `Python 3.11.x` or similar. If it does, Python is successfully installed!

### Step 3: Navigate to the Project Folder
Use the `cd` (Change Directory) command to navigate into the folder where this project is saved:
```cmd
cd "C:\Users\tangu\Project\antigravity\scratch\vbcua_app"
```

### Step 4: Create a Virtual Environment (Recommended)
A virtual environment keeps all the library packages separate inside the project folder so they don't conflict with other programs.
1. Run this command to create the environment named `venv`:
   ```cmd
   python -m venv venv
   ```
2. Activate the virtual environment by running:
   ```cmd
   venv\Scripts\activate
   ```
   Once activated, you will see `(venv)` appear at the beginning of your command line.

### Step 5: Install Project Dependencies
We need to install the required libraries listed in `requirements.txt` (like Streamlit for the UI, Librosa for audio features, ReportLab for PDF, etc.).
Run this command:
```cmd
pip install -r requirements.txt
```
*(This download might take a few minutes as it downloads the libraries. Please wait until it finishes and shows the command prompt prompt again).*

---

## 🚀 How to Run the Web Application

Now that everything is installed, starting the app is extremely easy!

1. Make sure you are in the project folder and the virtual environment `(venv)` is activated.
2. Run this command:
   ```cmd
   streamlit run app.py
   ```
3. A web page will automatically open in your default browser at `http://localhost:8501`. If it doesn't open automatically, hold `Ctrl` and click the URL printed in your command prompt.

---

## 🧪 How to Verify / Test the Project
We have included a test suite (`test_analyzer.py`) to verify that the math, logic, similarity scores, and fluency analytics are working correctly.
To run the verification test suite, run:
```cmd
python -m unittest test_analyzer.py
```
It should run 4 tests and output `OK`.

---

## 💡 How to Use the App (Demo Features)

When you open the web application, you will see a polished, modern dashboard. Here are three ways to demo it:

1. **Demo/Mock Mode (Recommended for instant testing)**:
   - In the sidebar, set **Speech-to-Text Mode** to **"Demo/Mock Mode (No Microphone Needed)"**.
   - Select a topic (e.g., *Machine Learning*).
   - Click **🚀 Analyze Explanation**.
   - The app will automatically load a mock speech transcript containing standard explanations and filler hesitations. You can review the scores, click through the tabs, look at the waveform, and download a PDF report immediately!
   
2. **Standard Recording Mode (Google Speech API)**:
   - Choose **Google Speech API (Online)**.
   - Choose a topic.
   - Click the record button, speak your explanation clearly into your computer mic, and press stop.
   - Click **🚀 Analyze Explanation** to see real-time custom analysis of your voice!

3. **Advanced local Whisper Mode**:
   - If you want a state-of-the-art offline speech recognizer, you can install Whisper:
     ```cmd
     pip install openai-whisper torch
     ```
   - *Note*: Local Whisper requires installing the `ffmpeg` tool on your Windows machine's system path. Since you are starting out, using the Google Speech API is much easier and works immediately!

---

## 📁 File Structure Overview

Here's what each file does:
- **`app.py`**: Controls the modern, glassmorphic user interface, tabs, and plots.
- **`analyzer.py`**: The brain of the project. Contains the semantic scoring models (Sentence-BERT / fallbacks) and audio feature extraction (Librosa pauses and volume metrics).
- **`transcriber.py`**: Handles converting audio speech to text using online speech APIs or mock generators.
- **`pdf_generator.py`**: Builds the custom, professional assessment report in PDF format.
- **`reference_concepts.json`**: Holds the reference definitions and key terms for the topics.
- **`requirements.txt`**: The shopping list of packages to install.
