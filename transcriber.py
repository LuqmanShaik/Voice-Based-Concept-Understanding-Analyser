import os
import speech_recognition as sr

def transcribe_audio(audio_path, method="google_speech", concept_name=None):
    """
    Transcribes audio file to text.
    Supports:
      - "google_speech": Google Web Speech API (Free, online, easy setup)
      - "whisper_local": OpenAI Whisper (Runs locally, requires torch & ffmpeg)
      - "mock": Mock transcription for demo/testing offline (adds filler words)
    """
    if method == "mock":
        # Generate custom mock transcription based on selected concept
        # so they can see filler words and analysis in action
        mock_texts = {
            "Machine Learning": (
                "So... machine learning is like, um, a part of artificial intelligence where we train "
                "algorithms on data. Basically, instead of writing code manually, the model learns "
                "patterns from the datasets. Um, there are different types like supervised learning and "
                "unsupervised learning. But, like, sometimes the model gets overfitted, which is bad. "
                "Overall, it helps make predictions on new data. Uh, yeah."
            ),
            "Cloud Computing": (
                "Cloud computing is basically, uh, delivering IT resources over the internet. So, like, "
                "instead of hosting physical databases or servers in your own office, you rent them "
                "on a pay-as-you-go basis. Um, the three main models are IaaS, PaaS, and SaaS. "
                "It's like really convenient because you don't need infrastructure, but uh... you "
                "need a stable internet connection. Yeah, basically."
            ),
            "Database Management Systems": (
                "Well, a DBMS is, um, software used to manage databases. It helps in creating and storing data. "
                "So, like, SQL is used for relational databases where data is stored in tables. "
                "And, uh, NoSQL is for unstructured data. The main thing is DBMS ensures data integrity "
                "and, you know, concurrency control so multiple users don't break things. Um, that is it."
            ),
            "Artificial Intelligence": (
                "Artificial intelligence is like... making machines mimic human intelligence. Uh, it includes "
                "machine learning, computer vision, and NLP. The goal is to make algorithms that can do reasoning "
                "and decision making. Um, so like, robot stuff and self-driving cars, basically. Yeah."
            )
        }
        return mock_texts.get(concept_name, "This is a mock transcription of the audio explanation. It contains some words like um, like, and uh to show how the system detects hesitation and pauses.")

    if method == "whisper_local":
        try:
            import whisper
            # Load small model for speed and lower memory usage
            model = whisper.load_model("tiny")
            result = model.transcribe(audio_path)
            return result.get("text", "").strip()
        except ImportError:
            raise ImportError(
                "Whisper library is not installed. Please run `pip install openai-whisper torch` "
                "and make sure 'ffmpeg' is installed on your system. Falling back to Google Speech API."
            )
        except Exception as e:
            raise Exception(f"Whisper transcription failed: {str(e)}. Falling back to Google Speech API.")

    # Default/Fallback: Google Speech Recognition (using speech_recognition library)
    r = sr.Recognizer()
    
    # Check if file exists
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found at: {audio_path}")
        
    try:
        with sr.AudioFile(audio_path) as source:
            # Adjust for noise (can be helpful for mic records)
            r.adjust_for_ambient_noise(source, duration=0.5)
            audio_data = r.record(source)
            
        text = r.recognize_google(audio_data)
        return text
    except sr.UnknownValueError:
        return "Speech Recognition could not understand the audio. It might be too noisy or silent."
    except sr.RequestError as e:
        return f"Could not request results from Google Speech Recognition service; check your internet connection. Error: {e}"
    except Exception as e:
        return f"An error occurred during transcription: {str(e)}"
