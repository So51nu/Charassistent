import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(static_image_mode=False,
                        max_num_hands=2,
                        min_detection_confidence=0.7,
                        min_tracking_confidence=0.7)

# Function to classify gestures based on finger states
def classify_gesture(fingers):
    # Each gesture is defined by a combination of open(1)/closed(0) states for 5 fingers
    gesture_map = {
        (0, 0, 0, 0, 0): "Fist",
        (1, 1, 1, 1, 1): "Open Hand",
        (1, 0, 0, 0, 0): "Thumbs Up",
        (0, 1, 0, 0, 0): "Index Up",
        (0, 1, 1, 0, 0): "Peace",
        (0, 1, 1, 1, 0): "Three Fingers",
        (0, 1, 1, 1, 1): "Four Fingers",
        (1, 1, 0, 0, 0): "Thumb + Index",
        (1, 0, 1, 0, 0): "Thumb + Middle",
        (1, 0, 0, 1, 0): "Thumb + Ring",
        (1, 0, 0, 0, 1): "Thumb + Pinky",
        (0, 1, 0, 1, 0): "Rock",
        (0, 1, 0, 0, 1): "Spider-Man",
        (1, 0, 1, 1, 1): "Four w/o Index",
        (1, 1, 1, 1, 0): "Four w/o Pinky",
        (0, 0, 1, 1, 1): "Last Three",
        (1, 0, 1, 0, 1): "Alt Wave",
        (0, 1, 1, 0, 1): "Claw",
        (1, 1, 0, 1, 1): "Vulcan Salute",
        (1, 0, 1, 1, 0): "Wave Like"
    }
    return gesture_map.get(tuple(fingers), "Unknown Gesture")

# Capture video
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            lm = hand_landmarks.landmark
            h, w, _ = frame.shape
            
            # Finger tips landmarks
            tips_ids = [4, 8, 12, 16, 20]
            fingers = []

            # Thumb
            if lm[tips_ids[0]].x < lm[tips_ids[0] - 1].x:
                fingers.append(1)
            else:
                fingers.append(0)

            # Fingers (Index to Pinky)
            for id in range(1, 5):
                if lm[tips_ids[id]].y < lm[tips_ids[id] - 2].y:
                    fingers.append(1)
                else:
                    fingers.append(0)

            gesture = classify_gesture(fingers)

            cv2.putText(frame, gesture, (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 2, cv2.LINE_AA)

            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Hand Sign Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
