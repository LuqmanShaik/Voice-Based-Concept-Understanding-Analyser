import re
import os
import numpy as np

# Try importing librosa and sentence_transformers, with fallback implementations if they aren't available
try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer, util
    # Delay model loading until first usage to avoid loading at import time
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

# Global model cache to avoid reloading
_model_cache = {}

def get_sentence_transformer_model():
    global _model_cache
    if not SENTENCE_TRANSFORMERS_AVAILABLE:
        return None
    if "model" not in _model_cache:
        # Load a lightweight and fast model (~120MB)
        _model_cache["model"] = SentenceTransformer("all-MiniLM-L6-v2")
    return _model_cache["model"]

def calculate_text_similarity_fallback(text1, text2):
    """
    Fallback Jaccard / Cosine Word Overlap similarity in case sentence-transformers is not available.
    """
    def get_words(text):
        return set(re.findall(r'\w+', text.lower()))
    
    words1 = get_words(text1)
    words2 = get_words(text2)
    
    if not words1 or not words2:
        return 0.0
        
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    
    # Jaccard index as similarity metric
    return float(len(intersection)) / len(union)

def analyze_semantic_understanding(user_transcript, reference_concept):
    """
    Compares the user's transcript to the reference concept using semantic embeddings and keyword matching.
    """
    ref_definition = reference_concept["definition"]
    ref_keywords = [k.lower() for k in reference_concept["keywords"]]
    
    # 1. Semantic Similarity Score
    similarity_score = 0.0
    used_fallback = False
    
    if not user_transcript.strip():
        similarity_score = 0.0
    elif SENTENCE_TRANSFORMERS_AVAILABLE:
        try:
            model = get_sentence_transformer_model()
            # Encode sentences to get their embeddings
            emb1 = model.encode(user_transcript, convert_to_tensor=True)
            emb2 = model.encode(ref_definition, convert_to_tensor=True)
            # Compute cosine similarity
            cos_sim = util.cos_sim(emb1, emb2).item()
            # Map similarity range (usually ~0.2 to 0.8) to a scale of 0 to 100
            similarity_score = max(0.0, min(100.0, (cos_sim + 0.1) * 110))
        except Exception:
            similarity_score = calculate_text_similarity_fallback(user_transcript, ref_definition) * 100
            used_fallback = True
    else:
        similarity_score = calculate_text_similarity_fallback(user_transcript, ref_definition) * 100
        used_fallback = True

    # 2. Keyword Check
    user_words = set(re.findall(r'\w+', user_transcript.lower()))
    matched_keywords = []
    missing_keywords = []
    
    for kw in ref_keywords:
        # Check if the keyword exists in the transcript (handles simple sub-word matches too)
        matched = False
        for word in user_words:
            if kw in word or word in kw:
                matched = True
                break
        if matched:
            matched_keywords.append(kw)
        else:
            missing_keywords.append(kw)
            
    # Calculate Keyword Coverage Score
    kw_coverage = len(matched_keywords) / len(ref_keywords) if ref_keywords else 0.0
    kw_score = kw_coverage * 100
    
    # Combine Similarity & Keywords into a semantic grade
    # 70% Embeddings, 30% Keyword coverage
    semantic_score = (similarity_score * 0.7) + (kw_score * 0.3)
    semantic_score = round(max(0.0, min(100.0, semantic_score)), 1)
    
    return {
        "semantic_score": semantic_score,
        "raw_similarity_score": round(similarity_score, 1),
        "keyword_coverage_score": round(kw_score, 1),
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "used_fallback": used_fallback
    }

def analyze_speech_fluency(audio_path, user_transcript):
    """
    Analyzes speech fluency metrics using librosa-based audio features and transcribed text.
    """
    # 1. Text-based metrics (Filler words & WPM)
    filler_words = ["um", "like", "uh", "eh", "basically", "so", "well", "actually", "er"]
    
    # Lowercase transcript and remove punctuation
    clean_text = re.sub(r'[^\w\s]', '', user_transcript.lower())
    words = clean_text.split()
    word_count = len(words)
    
    filler_counts = {}
    total_fillers = 0
    for filler in filler_words:
        # Match whole word fillers only
        matches = re.findall(rf'\b{filler}\b', clean_text)
        count = len(matches)
        if count > 0:
            filler_counts[filler] = count
            total_fillers += count

    # 2. Audio-based metrics using Librosa
    duration = 0.0
    pause_ratio = 0.0
    average_db = 0.0
    db_variance = 0.0
    waveform_data = None
    sample_rate = 22050
    
    # Generate mock features if Librosa fails or audio path is mock/missing
    is_mocked_audio = False
    
    if LIBROSA_AVAILABLE and audio_path and os.path.exists(audio_path):
        try:
            # Load audio (downsampled to 22.05 kHz)
            y, sr = librosa.load(audio_path, sr=None)
            duration = librosa.get_duration(y=y, sr=sr)
            sample_rate = sr
            
            # Subsample waveform data for rendering (e.g. max 1000 points to keep UI fast)
            step = max(1, len(y) // 1000)
            waveform_data = y[::step].tolist()
            
            # RMS energy timeline
            rms_frames = librosa.feature.rms(y=y)[0]
            # Convert to decibels relative to max energy
            rms_db = librosa.amplitude_to_db(rms_frames, ref=np.max)
            
            average_db = float(np.mean(rms_db))
            db_variance = float(np.var(rms_db))
            
            # Detect silence (non-silent intervals have db above a threshold, e.g., 25dB below peak)
            non_silent_intervals = librosa.effects.split(y, top_db=25)
            active_duration = sum([(end - start) / sr for start, end in non_silent_intervals])
            
            if duration > 0:
                # Silence ratio
                pause_ratio = max(0.0, min(1.0, (duration - active_duration) / duration))
            else:
                pause_ratio = 0.0
                
        except Exception:
            is_mocked_audio = True
    else:
        is_mocked_audio = True
        
    if is_mocked_audio:
        # If librosa is not available or audio file is missing (e.g. running mock demo)
        # Estimate duration based on word count (approx 130 WPM)
        duration = max(3.0, (word_count / 130.0) * 60.0)
        # Simulate pause ratio based on filler words
        pause_ratio = min(0.4, 0.05 + (total_fillers * 0.03))
        average_db = -20.0
        db_variance = 8.5
        # Generate dummy sine/noise waveform for visualization
        t = np.linspace(0, 10, 1000)
        waveform_data = (np.sin(t) * np.cos(t * 2) * 0.5 + np.random.normal(0, 0.05, 1000)).tolist()

    # Calculate WPM (Words Per Minute)
    wpm = (word_count / duration) * 60.0 if duration > 0 else 0.0
    
    # 3. Fluency Score Calculation (Out of 100)
    # Start at 100 points and apply deductions
    fluency_score = 100.0
    
    # Deduct for too many filler words
    # More than 2 fillers per 30 seconds starts hurting score
    fillers_per_min = (total_fillers / duration) * 60.0 if duration > 0 else 0
    filler_deduction = max(0, (fillers_per_min - 4) * 5) # 5 points per filler/min above 4
    fluency_score -= filler_deduction
    
    # Deduct for extreme pause ratios
    # Optimal pause ratio is 10% to 25% (breathing room + transition pauses)
    if pause_ratio > 0.25:
        # Too many pauses (hesitations)
        fluency_score -= (pause_ratio - 0.25) * 120
    elif pause_ratio < 0.05 and duration > 5:
        # Rushing, no breathing pauses
        fluency_score -= (0.05 - pause_ratio) * 100
        
    # Deduct for speech rate (WPM)
    # Optimal: 110 to 160 WPM
    if wpm > 160:
        # Speaking too fast
        fluency_score -= min(15.0, (wpm - 160) * 0.5)
    elif wpm < 110 and wpm > 0:
        # Speaking too slow
        fluency_score -= min(25.0, (110 - wpm) * 0.6)
        
    fluency_score = round(max(10.0, min(100.0, fluency_score)), 1)
    
    return {
        "duration_seconds": round(duration, 1),
        "word_count": word_count,
        "words_per_minute": round(wpm, 1),
        "total_fillers": total_fillers,
        "filler_counts": filler_counts,
        "pause_ratio": round(pause_ratio, 2),
        "average_rms_db": round(average_db, 1),
        "db_variance": round(db_variance, 1),
        "fluency_score": fluency_score,
        "waveform": waveform_data,
        "sample_rate": sample_rate,
        "is_mocked_audio": is_mocked_audio
    }

def get_overall_assessment(semantic_results, fluency_results):
    """
    Combines semantic and fluency results to compute the final score and qualitative feedback.
    """
    sem_score = semantic_results["semantic_score"]
    flu_score = fluency_results["fluency_score"]
    
    # Final score weighting: 70% Semantic Quality, 30% Verbal Fluency
    overall_score = (sem_score * 0.7) + (flu_score * 0.3)
    overall_score = round(max(0.0, min(100.0, overall_score)), 1)
    
    # Determine Qualitative Feedback Level
    if overall_score >= 80.0:
        level = "Strong Understanding"
        feedback = "Excellent! You explained the core concepts accurately and demonstrated strong subject matter command and good verbal fluency."
    elif overall_score >= 50.0:
        level = "Moderate Understanding"
        feedback = "Good effort. You covered some of the primary concepts but missed key elements or had some pauses/filler words that affected delivery."
    else:
        level = "Poor Understanding"
        feedback = "Needs improvement. The explanation lacks core conceptual terms, has low semantic alignment, or contains high pauses and filler words."
        
    return {
        "overall_score": overall_score,
        "comprehension_level": level,
        "qualitative_feedback": feedback
    }
