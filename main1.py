import cv2
import numpy as np

# Try to import FER for emotion detection
try:
    from fer.fer import FER
    emotion_detector = FER(mtcnn=False)  # Use basic mode
    EMOTION_AVAILABLE = True
    print("✅ Emotion detection loaded")
except ImportError:
    EMOTION_AVAILABLE = False
    print("⚠️ FER not installed - emotion detection disabled")
    print("Install with: pip install fer")

# ================= MEDIAPIPE =================

try:
    import mediapipe as mp
    mp_face_detection = mp.solutions.face_detection
    mp_drawing = mp.solutions.drawing_utils
    face_detection = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
    MEDIAPIPE_AVAILABLE = True
    print("✅ MediaPipe face detection loaded")
except:
    MEDIAPIPE_AVAILABLE = False
    print("⚠️ MediaPipe not available - using OpenCV fallback")

# ================= OPENCV MODELS =================

faceProto = "opencv_face_detector.pbtxt"
faceModel = "opencv_face_detector_uint8.pb"

ageProto = "age_deploy.prototxt"
ageModel = "age_net.caffemodel"

genderProto = "gender_deploy.prototxt"
genderModel = "gender_net.caffemodel"

faceNet = cv2.dnn.readNet(faceModel, faceProto)
ageNet = cv2.dnn.readNet(ageModel, ageProto)
genderNet = cv2.dnn.readNet(genderModel, genderProto)

MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
ageRanges = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']
ageMids = [1, 5, 10, 17.5, 28.5, 40.5, 50.5, 80]  # Midpoints of age ranges
genderList = ['Male', 'Female']

def faceBox(faceNet,frame):
    frameHeight=frame.shape[0]
    frameWidth=frame.shape[1]
    blob=cv2.dnn.blobFromImage(frame,1.0,(227,227),[104,117,123],swapRB=False)
    faceNet.setInput(blob)
    detection=faceNet.forward()
    bboxs=[]
    for i in range(detection.shape[2]):
        confidence=detection[0,0,i,2]
        if confidence>0.7:
            x1=int(detection[0,0,i,3]*frameWidth)
            y1=int(detection[0,0,i,4]*frameHeight)
            x2=int(detection[0,0,i,5]*frameWidth)
            y2=int(detection[0,0,i,6]*frameHeight)
            bboxs.append([x1,y1,x2,y2])
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),1)
    return frame, bboxs

def estimate_age(agePreds):
    """Convert age predictions to more accurate age estimate"""
    ageIndex = agePreds[0].argmax()
    confidence = agePreds[0][ageIndex]
    
    # If high confidence, use midpoint of range
    if confidence > 0.8:
        return ageMids[ageIndex]
    
    # Otherwise, interpolate between adjacent ranges
    sorted_indices = np.argsort(agePreds[0])[::-1]  # Sort by confidence descending
    top1_idx = sorted_indices[0]
    top2_idx = sorted_indices[1]
    
    # Weighted average of top 2 predictions
    weight1 = agePreds[0][top1_idx]
    weight2 = agePreds[0][top2_idx]
    total_weight = weight1 + weight2
    
    age1 = ageMids[top1_idx]
    age2 = ageMids[top2_idx]
    
    estimated_age = (age1 * weight1 + age2 * weight2) / total_weight
    return int(estimated_age)

# ================= CAMERA =================

video = cv2.VideoCapture(0)

if not video.isOpened():
    print("❌ Camera not working")
    exit()

# ================= MAIN LOOP =================

while True:
    ret, frame = video.read()
    if not ret:
        break
    
    if MEDIAPIPE_AVAILABLE:
        # Use MediaPipe for face detection
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb_frame)
        
        if results.detections:
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                ih, iw, _ = frame.shape
                x1 = int(bboxC.xmin * iw)
                y1 = int(bboxC.ymin * ih)
                x2 = int((bboxC.xmin + bboxC.width) * iw)
                y2 = int((bboxC.ymin + bboxC.height) * ih)
                
                # Ensure coordinates are within frame bounds
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(iw-1, x2), min(ih-1, y2)
                
                # Extract face region for age/gender/emotion
                face = frame[y1:y2, x1:x2]
                if face.size == 0:
                    continue
                
                # Age and gender detection
                blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)
                genderNet.setInput(blob)
                genderPreds = genderNet.forward()
                gender = genderList[genderPreds[0].argmax()]
                
                ageNet.setInput(blob)
                agePreds = ageNet.forward()
                age = estimate_age(agePreds)
                
                # Emotion detection
                emotion = "Unknown"
                if EMOTION_AVAILABLE:
                    try:
                        # Convert BGR to RGB for FER
                        rgb_face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                        emotions = emotion_detector.detect_emotions(rgb_face)
                        if emotions:
                            emotion_scores = emotions[0]['emotions']
                            emotion = max(emotion_scores, key=emotion_scores.get)
                    except:
                        emotion = "Error"
                
                label = f"Age: {age}, {gender}, {emotion}"
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw label background
                cv2.rectangle(frame, (x1, y1-30), (x2, y1), (0, 255, 0), -1)
                
                # Draw text
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    else:
        # Fallback to OpenCV face detection
        frame, bboxs = faceBox(faceNet, frame)
        for bbox in bboxs:
            x1, y1, x2, y2 = bbox
            # Correct face region extraction with padding
            padding = 20
            x1_pad = max(0, x1 - padding)
            y1_pad = max(0, y1 - padding)
            x2_pad = min(frame.shape[1] - 1, x2 + padding)
            y2_pad = min(frame.shape[0] - 1, y2 + padding)
            face = frame[y1_pad:y2_pad, x1_pad:x2_pad]
            if face.size == 0:
                continue
            blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)
            genderNet.setInput(blob)
            genderPreds = genderNet.forward()
            gender = genderList[genderPreds[0].argmax()]
            ageNet.setInput(blob)
            agePreds = ageNet.forward()
            age = estimate_age(agePreds)
            
            # Emotion detection
            emotion = "Unknown"
            if EMOTION_AVAILABLE:
                try:
                    # Convert BGR to RGB for FER
                    rgb_face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                    emotions = emotion_detector.detect_emotions(rgb_face)
                    if emotions:
                        emotion_scores = emotions[0]['emotions']
                        emotion = max(emotion_scores, key=emotion_scores.get)
                except:
                    emotion = "Error"
            
            label = f"Age: {age}, {gender}, {emotion}"
            cv2.rectangle(frame, (x1, y1-30), (x2, y1), (0, 255, 0), -1)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    
    cv2.imshow("Age-Gender-Emotion Detection (MediaPipe)", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()