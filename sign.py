import cv2
import mediapipe as mp
import time
import subprocess
import os  # For shutdown

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

prev_frame_time = 0
right_hand_was_raised = False
notepad_opened = False

print("""
Gesture Controls:
- Raise right hand above head → Task 1: Open Notepad
- 👍 Thumbs up → Task 2: Close program
- 🙌 Both hands above head → Task 3: Shutdown PC
""")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    hand_results = hands.process(rgb_frame)

    if hand_results.multi_hand_landmarks:
        for hand_landmarks in hand_results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style()
            )

    try:
        above_head_count = 0
        thumbs_up_detected = False
        right_hand_raised = False

        if hand_results.multi_hand_landmarks and hand_results.multi_handedness:
            for idx, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
                hand_label = hand_results.multi_handedness[idx].classification[0].label

                middle_tip_y = hand_landmarks.landmark[12].y * h
                thumb_tip_y = hand_landmarks.landmark[4].y * h
                thumb_ip_y = hand_landmarks.landmark[3].y * h
                index_tip_y = hand_landmarks.landmark[8].y * h
                ring_tip_y = hand_landmarks.landmark[16].y * h
                pinky_tip_y = hand_landmarks.landmark[20].y * h

                # Above head detection
                if middle_tip_y < h * 0.25:
                    above_head_count += 1
                    if hand_label == "Right":
                        right_hand_raised = True

                # Thumbs up detection
                if (thumb_tip_y < thumb_ip_y and
                    index_tip_y > thumb_ip_y and
                    ring_tip_y > thumb_ip_y and
                    pinky_tip_y > thumb_ip_y):
                    thumbs_up_detected = True

        # Task 1: Open Notepad
        if right_hand_raised:
            cv2.putText(frame, "Task 1: Opening Notepad", (50, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            if not notepad_opened:
                print("✅ Task 1: Opening Notepad...")
                subprocess.Popen(["notepad.exe"])
                notepad_opened = True
            right_hand_was_raised = True

        # Close program if hand lowered after Task 1
        if right_hand_was_raised and not right_hand_raised:
            print("👋 Right hand lowered — closing program.")
            break

        # Task 2: Thumbs up → Close program
        if thumbs_up_detected:
            print("👍 Task 2: Closing program...")
            break

        # Task 3: Both hands above head → Shutdown PC
        if above_head_count >= 2:
            print("⚠ Task 3: Shutting down PC in 5 seconds...")
            os.system("shutdown /s /t 5")
            break

    except Exception as e:
        print("Gesture check error:", e)

    new_frame_time = time.time()
    fps = 1 / (new_frame_time - prev_frame_time) if prev_frame_time != 0 else 0
    prev_frame_time = new_frame_time
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Gesture Detection (Notepad / Shutdown)', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
