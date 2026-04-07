#!/usr/bin/env python3
"""
COMPLETE MULTIMODAL EMOTION RECOGNITION SYSTEM
Final Production-Ready Version

Features:
- Real-time facial emotion recognition (7 emotions)
- Age and gender estimation
- Hand gesture recognition
- Body pose analysis
- Multimodal fusion
- Voice output with empathetic responses
- Professional UI with stats

Author: Kapil
Version: 1.0 Final
"""

import sys
import subprocess
import time

# Dependency check helper
def install_dependencies():
    """Verify required packages are installed."""
    packages = {
        'cv2': 'opencv-python',
        'numpy': 'numpy',
        'mediapipe': 'mediapipe',
        'fer': 'fer',
        'deepface': 'deepface',
        'pyttsx3': 'pyttsx3'
    }
    
    print("🔧 Checking dependencies...")
    missing = []
    for module, package in packages.items():
        try:
            __import__(module)
        except ImportError:
            missing.append((module, package))

    if missing:
        print("❌ Missing required Python packages:")
        for _, package in missing:
            print(f"   - {package}")
        print("\nPlease install them in your active Python environment before running this script:")
        for _, package in missing:
            print(f"    python -m pip install {package}")
        print("\nIf you are using a virtual environment, activate it first.")
        sys.exit(1)

    print("✅ All dependencies ready!\n")

# Verify dependencies before starting
install_dependencies()

# Now import everything
import cv2
import numpy as np
import mediapipe as mp
from collections import deque, Counter
import threading
import warnings
warnings.filterwarnings('ignore')

try:
    from fer import FER
    FER_AVAILABLE = True
except ImportError:
    FER_AVAILABLE = False
    print("⚠️ FER library not available - facial emotion detection disabled")

try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except Exception as e:
    DEEPFACE_AVAILABLE = False
    print(f"⚠️ DeepFace library not available - age/gender detection disabled ({e})")

try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False
    print("⚠️ pyttsx3 library not available - text-to-speech disabled")

class EmotionRecognitionSystem:
    """
    Complete Multimodal Emotion Recognition System
    Integrates: Face + Age + Gender + Gesture + Pose + Voice
    """
    
    def __init__(self):
        """Initialize all components"""
        print("\n" + "="*70)
        print("🚀 MULTIMODAL EMOTION RECOGNITION SYSTEM")
        print("="*70)
        print("\n📋 Initializing components...\n")
        
        # 1. Facial Emotion Recognition
        print("1/6 Loading facial emotion detector...")
        if FER_AVAILABLE:
            try:
                self.emotion_detector = FER(mtcnn=True)
                print("    ✅ FER model loaded (7 emotions)")
            except:
                self.emotion_detector = FER(mtcnn=False)
                print("    ✅ FER model loaded (basic mode)")
        else:
            self.emotion_detector = None
            print("    ⚠️ FER not available - emotion detection disabled")
        
        # 2. MediaPipe for Hands
        print("2/6 Loading hand gesture detector...")
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5
        )
        print("    ✅ Hand tracking ready")
        
        # 3. MediaPipe for Pose
        print("3/6 Loading body pose detector...")
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        print("    ✅ Pose tracking ready")
        
        # 4. MediaPipe Drawing Utils
        self.mp_drawing = mp.solutions.drawing_utils
        
        # 5. Text-to-Speech Engine
        print("4/6 Loading text-to-speech engine...")
        if PYTTSX3_AVAILABLE:
            try:
                self.tts_engine = pyttsx3.init()
                self.tts_engine.setProperty('rate', 155)
                self.tts_engine.setProperty('volume', 0.9)
                voices = self.tts_engine.getProperty('voices')
                if len(voices) > 0:
                    self.tts_engine.setProperty('voice', voices[0].id)
                self.tts_available = True
                print("    ✅ TTS engine ready")
            except Exception as e:
                self.tts_available = False
                print(f"    ⚠️ TTS not available: {e}")
        else:
            self.tts_available = False
            print("    ⚠️ pyttsx3 not available - TTS disabled")
        
        # 6. Face Cascade for backup detection
        print("5/6 Loading face detector...")
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        print("    ✅ Face cascade ready")
        
        print("6/6 Initializing system parameters...")
        
        # Emotion labels
        self.emotions = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        
        # History buffers for smoothing
        self.emotion_history = deque(maxlen=12)
        self.gesture_history = deque(maxlen=8)
        self.confidence_history = deque(maxlen=10)
        
        # Fusion weights
        self.fusion_weights = {
            'face': 0.50,
            'gesture': 0.30,
            'age_gender': 0.20
        }
        
        # Gesture-to-emotion mapping
        self.gesture_map = {
            'thumbs_up': 'happy',
            'thumbs_down': 'sad',
            'peace_sign': 'happy',
            'wave': 'happy',
            'fist': 'angry',
            'open_palm': 'surprise',
            'crossed_arms': 'angry',
            'hands_up': 'surprise',
            'pointing': 'angry'
        }
        
        # Empathetic responses
        self.emotion_responses = {
            'happy': [
                "I love seeing you smile! Keep that positive energy going!",
                "Your happiness is contagious! What a great mood!",
                "Wonderful to see you so cheerful today!",
                "That smile really brightens up the room!"
            ],
            'sad': [
                "I notice you seem a bit down. I'm here if you need someone.",
                "It's okay to feel sad. Take your time, everything will be alright.",
                "I sense some sadness. Remember, this too shall pass.",
                "You're not alone. Would you like to talk about what's on your mind?"
            ],
            'angry': [
                "I can see you're upset. Take a deep breath with me.",
                "It's natural to feel angry. Let's work through this calmly.",
                "I notice some tension. How can I help you feel better?",
                "Your feelings are valid. Take a moment to center yourself."
            ],
            'surprise': [
                "Wow! Something really caught you off guard there!",
                "That's quite a surprise! Unexpected moments are interesting!",
                "I see you're surprised! Life is full of unexpected turns!",
                "What a reaction! Something amazing just happened!"
            ],
            'fear': [
                "I sense some worry. Remember, you're safe here.",
                "It's okay to feel scared. You're braver than you know.",
                "Take a deep breath. Everything is going to be okay.",
                "I'm here with you. Fear is temporary, courage is forever."
            ],
            'disgust': [
                "I notice some displeasure. That's completely valid.",
                "Not everything is pleasant, and that's perfectly okay.",
                "Your reaction is understood. Some things are just unpleasant.",
                "It's alright to feel that way about certain things."
            ],
            'neutral': [
                "You seem calm and composed. That's a great state to be in.",
                "I see you're in a balanced mood. Very peaceful!",
                "Nice to see you relaxed and centered.",
                "You look perfectly at ease. Enjoy this moment of calm."
            ]
        }
        
        # State variables
        self.frame_count = 0
        self.current_age = None
        self.current_gender = None
        self.last_speech_time = 0
        self.speech_cooldown = 15  # seconds between automatic speeches
        self.last_detected_emotion = 'neutral'
        self.speaking = False
        
        # Statistics
        self.total_frames = 0
        self.emotions_detected = {emotion: 0 for emotion in self.emotions}
        
        print("    ✅ System parameters initialized")
        print("\n✅ ALL SYSTEMS READY!\n")
        print("="*70)
    
    def detect_face_emotion(self, frame):
        """Detect emotion from facial expression"""
        if not FER_AVAILABLE or self.emotion_detector is None:
            return None, 0, None, {}
        
        try:
            # Convert OpenCV BGR image to RGB for FER
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Use FER library
            emotions = self.emotion_detector.detect_emotions(rgb_frame)
            
            if emotions and len(emotions) > 0:
                # Get first detected face
                face_data = emotions[0]
                emotion_scores = face_data['emotions']
                box = face_data['box']
                
                # Get dominant emotion
                dominant = max(emotion_scores, key=emotion_scores.get)
                confidence = emotion_scores[dominant]
                
                return dominant, confidence, box, emotion_scores
            
            return None, 0, None, {}
        except Exception:
            return None, 0, None, {}
    
    def detect_age_gender(self, frame):
        """Detect age and gender (runs less frequently for performance)"""
        if not DEEPFACE_AVAILABLE:
            return self.current_age, self.current_gender
        
        try:
            # Only run every 90 frames for performance
            if self.frame_count % 90 == 0:
                result = DeepFace.analyze(
                    frame,
                    actions=['age', 'gender'],
                    enforce_detection=False,
                    silent=True
                )
                
                if isinstance(result, list):
                    result = result[0]
                
                self.current_age = int(result.get('age', 25))
                self.current_gender = result.get('dominant_gender', 'Unknown')
            
            return self.current_age, self.current_gender
        except:
            return self.current_age, self.current_gender
    
    def detect_hand_gestures(self, frame):
        """Detect hand gestures using MediaPipe"""
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb)
            
            if not results.multi_hand_landmarks:
                return None
            
            for hand_landmarks in results.multi_hand_landmarks:
                landmarks = hand_landmarks.landmark
                
                # Get key points
                thumb_tip = landmarks[self.mp_hands.HandLandmark.THUMB_TIP]
                thumb_ip = landmarks[self.mp_hands.HandLandmark.THUMB_IP]
                index_tip = landmarks[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
                index_mcp = landmarks[self.mp_hands.HandLandmark.INDEX_FINGER_MCP]
                middle_tip = landmarks[self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
                ring_tip = landmarks[self.mp_hands.HandLandmark.RING_FINGER_TIP]
                pinky_tip = landmarks[self.mp_hands.HandLandmark.PINKY_TIP]
                wrist = landmarks[self.mp_hands.HandLandmark.WRIST]
                
                # Thumbs up detection
                if thumb_tip.y < thumb_ip.y < index_mcp.y:
                    if index_tip.y > index_mcp.y:
                        return 'thumbs_up'
                
                # Thumbs down
                if thumb_tip.y > thumb_ip.y > index_mcp.y:
                    if index_tip.y > index_mcp.y:
                        return 'thumbs_down'
                
                # Peace sign (V)
                index_up = index_tip.y < index_mcp.y
                middle_up = middle_tip.y < index_mcp.y
                ring_down = ring_tip.y > index_mcp.y
                pinky_down = pinky_tip.y > index_mcp.y
                
                if index_up and middle_up and ring_down and pinky_down:
                    return 'peace_sign'
                
                # Open palm (all fingers extended)
                fingers_up = sum([
                    index_tip.y < index_mcp.y,
                    middle_tip.y < landmarks[self.mp_hands.HandLandmark.MIDDLE_FINGER_MCP].y,
                    ring_tip.y < landmarks[self.mp_hands.HandLandmark.RING_FINGER_MCP].y,
                    pinky_tip.y < landmarks[self.mp_hands.HandLandmark.PINKY_MCP].y
                ])
                
                if fingers_up >= 4:
                    return 'open_palm'
                
                # Fist (all fingers closed)
                if fingers_up == 0:
                    return 'fist'
                
                # Wave (hand moving side to side)
                if abs(wrist.x - 0.5) > 0.35:
                    return 'wave'
                
                # Pointing (only index up)
                if index_up and not middle_up and not ring_down:
                    return 'pointing'
            
            return None
        except:
            return None
    
    def detect_body_pose(self, frame):
        """Detect body language and poses"""
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb)
            
            if not results.pose_landmarks:
                return None
            
            landmarks = results.pose_landmarks.landmark
            
            # Get key body points
            left_wrist = landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST]
            right_wrist = landmarks[self.mp_pose.PoseLandmark.RIGHT_WRIST]
            left_elbow = landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW]
            right_elbow = landmarks[self.mp_pose.PoseLandmark.RIGHT_ELBOW]
            left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
            nose = landmarks[self.mp_pose.PoseLandmark.NOSE]
            
            # Crossed arms detection
            arms_crossed = (
                abs(left_wrist.x - right_shoulder.x) < 0.15 and
                abs(right_wrist.x - left_shoulder.x) < 0.15 and
                left_elbow.y < left_shoulder.y and
                right_elbow.y < right_shoulder.y
            )
            
            if arms_crossed:
                return 'crossed_arms'
            
            # Hands up detection (surprise/surrender)
            hands_up = (
                left_wrist.y < left_shoulder.y - 0.1 and
                right_wrist.y < right_shoulder.y - 0.1 and
                left_wrist.y < nose.y and
                right_wrist.y < nose.y
            )
            
            if hands_up:
                return 'hands_up'
            
            return None
        except:
            return None
    
    def fuse_modalities(self, face_emotion, face_conf, gesture, age, gender):
        """Intelligent multimodal fusion"""
        scores = {}
        
        # Initialize scores for all emotions
        for emotion in self.emotions:
            scores[emotion] = 0.0
        
        # 1. Facial emotion (50% weight)
        if face_emotion and face_conf > 0.3:
            scores[face_emotion] += face_conf * self.fusion_weights['face']
        
        # 2. Gesture emotion (30% weight)
        if gesture in self.gesture_map:
            gesture_emotion = self.gesture_map[gesture]
            scores[gesture_emotion] += self.fusion_weights['gesture']
        
        # 3. Age/Gender contextual boost (20% weight)
        if age and gender:
            boost = self.fusion_weights['age_gender']
            
            # Younger people often more expressive
            if age < 30:
                if 'happy' in scores:
                    scores['happy'] += boost * 0.5
                if 'surprise' in scores:
                    scores['surprise'] += boost * 0.3
            
            # Older people might be more composed
            elif age > 50:
                if 'neutral' in scores:
                    scores['neutral'] += boost * 0.4
        
        # Get final emotion
        if max(scores.values()) > 0:
            final_emotion = max(scores, key=scores.get)
            final_confidence = min(scores[final_emotion], 1.0)
            return final_emotion, final_confidence
        
        return 'neutral', 0.5
    
    def smooth_emotion(self, emotion, confidence):
        """Smooth emotions using history"""
        self.emotion_history.append(emotion)
        self.confidence_history.append(confidence)
        
        if len(self.emotion_history) < 5:
            return emotion, confidence
        
        # Get most common emotion
        emotion_counts = Counter(self.emotion_history)
        smoothed_emotion = emotion_counts.most_common(1)[0][0]
        
        # Average confidence
        smoothed_confidence = np.mean(list(self.confidence_history))
        
        return smoothed_emotion, smoothed_confidence
    
    def speak(self, text):
        """Speak text using TTS (non-blocking)"""
        if not self.tts_available or self.speaking:
            return
        
        def _speak():
            self.speaking = True
            try:
                self.tts_engine.say(text)
                self.tts_engine.runAndWait()
            except:
                pass
            finally:
                self.speaking = False
        
        thread = threading.Thread(target=_speak, daemon=True)
        thread.start()
    
    def get_response(self, emotion):
        """Get empathetic response for emotion"""
        import random
        responses = self.emotion_responses.get(emotion, ["I'm sensing your emotions."])
        return random.choice(responses)
    
    def draw_interface(self, frame, emotion, confidence, age, gender, gesture, pose, emotion_scores, fps):
        """Draw beautiful UI overlay"""
        h, w = frame.shape[:2]
        overlay = frame.copy()
        
        # Top bar (dark background)
        cv2.rectangle(overlay, (0, 0), (w, 180), (30, 30, 30), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Main emotion display
        emotion_color = self.get_emotion_color(emotion)
        cv2.putText(frame, f"EMOTION: {emotion.upper()}", 
                   (25, 50), cv2.FONT_HERSHEY_BOLD, 1.3, emotion_color, 3)
        
        # Confidence bar
        bar_width = int(350 * confidence)
        cv2.rectangle(frame, (25, 75), (375, 100), (60, 60, 60), -1)
        cv2.rectangle(frame, (25, 75), (25 + bar_width, 100), emotion_color, -1)
        cv2.putText(frame, f"{confidence:.1%}", 
                   (390, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Age and Gender
        if age and gender:
            info_text = f"Age: {age}  |  Gender: {gender}"
            cv2.putText(frame, info_text, 
                       (25, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 200, 255), 2)
        
        # Gesture indicator
        if gesture:
            cv2.putText(frame, f"Gesture: {gesture.replace('_', ' ').title()}", 
                       (25, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 200), 2)
        
        # Right side info
        cv2.putText(frame, f"FPS: {fps}", 
                   (w - 150, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Frame: {self.total_frames}", 
                   (w - 200, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Bottom panel - Emotion breakdown
        if emotion_scores:
            bottom_y = h - 250
            cv2.rectangle(overlay, (0, bottom_y), (w, h), (20, 20, 20), -1)
            frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
            
            cv2.putText(frame, "EMOTION ANALYSIS:", 
                       (25, bottom_y + 35), cv2.FONT_HERSHEY_BOLD, 0.7, (255, 255, 255), 2)
            
            y_pos = bottom_y + 70
            sorted_emotions = sorted(emotion_scores.items(), key=lambda x: x[1], reverse=True)[:6]
            
            for emo, score in sorted_emotions:
                bar_len = int(250 * score)
                emo_color = self.get_emotion_color(emo)
                
                # Emotion bar
                cv2.rectangle(frame, (25, y_pos), (275, y_pos + 20), (50, 50, 50), -1)
                cv2.rectangle(frame, (25, y_pos), (25 + bar_len, y_pos + 20), emo_color, -1)
                
                # Label
                cv2.putText(frame, f"{emo.capitalize()}: {score:.2f}", 
                           (290, y_pos + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                y_pos += 30
        
        # Controls info
        controls_text = "Controls: [Q]uit  [S]peak  [SPACE]Screenshot  [R]eset Stats"
        cv2.putText(frame, controls_text, 
                   (25, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        
        return frame
    
    def get_emotion_color(self, emotion):
        """Get color for emotion"""
        colors = {
            'happy': (0, 255, 100),
            'sad': (255, 100, 100),
            'angry': (0, 50, 255),
            'surprise': (255, 200, 0),
            'fear': (150, 0, 200),
            'disgust': (0, 150, 150),
            'neutral': (200, 200, 200)
        }
        return colors.get(emotion, (255, 255, 255))
    
    def run(self):
        """Main application loop"""
        print("\n🎬 Starting camera...")
        print("="*70)
        print("\n📋 CONTROLS:")
        print("  Q or ESC  - Quit application")
        print("  S         - Speak current emotion")
        print("  SPACE     - Take screenshot")
        print("  R         - Reset statistics")
        print("\n✨ ACTIVE FEATURES:")
        print("  ✓ Real-time emotion detection (7 emotions)")
        print("  ✓ Age and gender estimation")
        print("  ✓ Hand gesture recognition")
        print("  ✓ Body pose analysis")
        print("  ✓ Intelligent multimodal fusion")
        print("  ✓ Empathetic voice responses")
        print("  ✓ Emotion smoothing & filtering")
        print("\n🎤 Auto-speech: Every 15 seconds")
        print("="*70 + "\n")
        
        # Open camera
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ ERROR: Cannot access camera!")
            print("\n🔍 Troubleshooting:")
            print("  1. Check if camera is connected")
            print("  2. Check camera permissions")
            print("  3. Close other apps using camera")
            print("  4. Try running as administrator")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("✅ Camera started successfully!\n")
        
        # FPS calculation
        fps_start = time.time()
        fps_counter = 0
        fps = 0
        
        print("🎥 SYSTEM RUNNING - Point your face at the camera!\n")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Failed to grab frame")
                break
            
            self.frame_count += 1
            self.total_frames += 1
            fps_counter += 1
            
            # Calculate FPS
            if time.time() - fps_start > 1:
                fps = fps_counter
                fps_counter = 0
                fps_start = time.time()
            
            # Detect all modalities
            face_emotion, face_conf, face_box, emotion_scores = self.detect_face_emotion(frame)
            age, gender = self.detect_age_gender(frame)
            hand_gesture = self.detect_hand_gestures(frame)
            body_pose = self.detect_body_pose(frame)
            
            # Combine gesture sources
            gesture = hand_gesture or body_pose
            if gesture:
                self.gesture_history.append(gesture)
                if len(self.gesture_history) >= 3:
                    gesture = Counter(self.gesture_history).most_common(1)[0][0]
            
            # Fuse all modalities
            fused_emotion, fused_confidence = self.fuse_modalities(
                face_emotion, face_conf, gesture, age, gender
            )
            
            # Smooth result
            final_emotion, final_confidence = self.smooth_emotion(
                fused_emotion, fused_confidence
            )
            
            # Update statistics
            self.emotions_detected[final_emotion] += 1
            self.last_detected_emotion = final_emotion
            
            # Draw face box if detected
            if face_box:
                x, y, w, h = face_box
                color = self.get_emotion_color(final_emotion)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
                cv2.putText(frame, final_emotion.upper(), 
                           (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            
            # Draw UI
            frame = self.draw_interface(
                frame, final_emotion, final_confidence, 
                age, gender, gesture, body_pose, 
                emotion_scores, fps
            )
            
            # Auto-speak
            current_time = time.time()
            if (final_confidence > 0.65 and 
                current_time - self.last_speech_time > self.speech_cooldown and
                not self.speaking):
                response = self.get_response(final_emotion)
                self.speak(response)
                self.last_speech_time = current_time
                print(f"🔊 Auto-speech: {response}")
            
            # Display frame
            cv2.imshow('Multimodal Emotion Recognition System - By Kapil', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == ord('Q') or key == 27:  # Q or ESC
                print("\n👋 Shutting down system...")
                break
            
            elif key == ord('s') or key == ord('S'):
                response = self.get_response(final_emotion)
                self.speak(response)
                print(f"🔊 Manual speech: {response}")
            
            elif key == ord(' '):  # Spacebar
                filename = f"emotion_capture_{int(time.time())}.png"
                cv2.imwrite(filename, frame)
                print(f"📸 Screenshot saved: {filename}")
            
            elif key == ord('r') or key == ord('R'):
                self.emotions_detected = {e: 0 for e in self.emotions}
                self.total_frames = 0
                print("🔄 Statistics reset")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Print session summary
        print("\n" + "="*70)
        print("📊 SESSION SUMMARY")
        print("="*70)
        print(f"\nTotal Frames Processed: {self.total_frames}")
        print("\nEmotion Distribution:")
        for emotion, count in sorted(self.emotions_detected.items(), key=lambda x: x[1], reverse=True):
            if count > 0:
                percentage = (count / self.total_frames) * 100 if self.total_frames > 0 else 0
                bar = '█' * int(percentage / 5)
                print(f"  {emotion.capitalize():12} {bar:20} {count:5} ({percentage:.1f}%)")
        
        print("\n✅ System shutdown complete!")
        print("="*70)
        print("\nThank you for using the Multimodal Emotion Recognition System!")
        print("Created by: Kapil\n")

def main():
    """Entry point"""
    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║                                                                  ║
    ║          MULTIMODAL EMOTION RECOGNITION SYSTEM                  ║
    ║                  Final Production Version                        ║
    ║                                                                  ║
    ║  Features:                                                       ║
    ║  • Real-time facial emotion detection (7 emotions)               ║
    ║  • Age and gender estimation                                     ║
    ║  • Hand gesture recognition (thumbs, peace, wave, etc.)          ║
    ║  • Body pose analysis (crossed arms, hands up)                   ║
    ║  • Intelligent multimodal fusion                                 ║
    ║  • Empathetic voice responses                                    ║
    ║  • Professional UI with real-time statistics                     ║
    ║                                                                  ║
    ║  Author: Kapil                                                   ║
    ║  Version: 1.0 Final                                              ║
    ║                                                                  ║
    ╚══════════════════════════════════════════════════════════════════╝
    """)
    
    try:
        system = EmotionRecognitionSystem()
        system.run()
    except KeyboardInterrupt:
        print("\n\n⚠️  System interrupted by user")
    except Exception as e:
        print(f"\n❌ Critical Error: {e}")
        print("\n📋 Error Details:")
        import traceback
        traceback.print_exc()
        print("\n💡 Troubleshooting Tips:")
        print("  1. Ensure camera is connected and accessible")
        print("  2. Check all dependencies are installed")
        print("  3. Try running: pip install --upgrade opencv-python fer deepface mediapipe pyttsx3")
        print("  4. Restart your computer and try again")

if __name__ == "__main__":
    main()
