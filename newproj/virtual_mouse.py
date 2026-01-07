import cv2
import mediapipe as mp
import pyautogui
import time
import math

# Webcam setup
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(3, 640)  # width
cap.set(4, 480)  # height

# Mediapipe hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Screen size
screen_width, screen_height = pyautogui.size()

# Smoothing
prev_x, prev_y = 0, 0
smoothening = 7

# Click cooldown
click_time = 0
click_delay = 0.3  # faster reaction

# Drag state
dragging = False

print("Virtual Mouse Started - Full Screen Control.")
print("Press 'q' to quit.")

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    output = hands.process(frame_rgb)

    if output.multi_hand_landmarks:
        for hand_landmarks in output.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            lm_list = hand_landmarks.landmark

            # Finger tips positions
            index_x, index_y = int(lm_list[8].x * 640), int(lm_list[8].y * 480)
            middle_x, middle_y = int(lm_list[12].x * 640), int(lm_list[12].y * 480)
            thumb_x, thumb_y = int(lm_list[4].x * 640), int(lm_list[4].y * 480)

            # Map full camera frame to full screen
            screen_x = screen_width / 640 * index_x
            screen_y = screen_height / 480 * index_y

            # Smooth cursor movement
            curr_x = prev_x + (screen_x - prev_x) / smoothening
            curr_y = prev_y + (screen_y - prev_y) / smoothening
            pyautogui.moveTo(curr_x, curr_y)
            prev_x, prev_y = curr_x, curr_y

            # Draw finger tips
            cv2.circle(frame, (index_x, index_y), 10, (0, 255, 255), cv2.FILLED)
            cv2.circle(frame, (middle_x, middle_y), 10, (255, 255, 0), cv2.FILLED)
            cv2.circle(frame, (thumb_x, thumb_y), 10, (0, 255, 255), cv2.FILLED)

            # Distances
            distance_index_thumb = math.hypot(index_x - thumb_x, index_y - thumb_y)
            distance_middle_thumb = math.hypot(middle_x - thumb_x, middle_y - thumb_y)

            # LEFT CLICK: Index + Thumb
            if distance_index_thumb < 30 and (time.time() - click_time) > click_delay:
                pyautogui.click()
                click_time = time.time()
                cv2.circle(frame, ((index_x + thumb_x)//2, (index_y + thumb_y)//2), 15, (0, 0, 255), cv2.FILLED)

            # DRAG: Middle + Thumb
            if distance_middle_thumb < 30 and not dragging:
                pyautogui.mouseDown()
                dragging = True
                cv2.circle(frame, ((middle_x + thumb_x)//2, (middle_y + thumb_y)//2), 15, (0, 0, 255), cv2.FILLED)
            elif distance_middle_thumb >= 30 and dragging:
                pyautogui.mouseUp()
                dragging = False

    cv2.imshow("Virtual Mouse - Full Screen", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
