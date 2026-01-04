import cv2
import mediapipe as mp
import numpy as np
import time
import math

# -----------------------------
# MediaPipe Hands setup
# -----------------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -----------------------------
# Game variables
# -----------------------------
ball_pos = None          # (x, y) of ball
ball_radius = 20
ball_in_flight = False
ball_vel = np.array([0.0, 0.0])  # velocity (vx, vy)
gravity = 0.5                      # simple gravity

score = 0

# Hoop position (relative to frame size; we'll compute actual coords after first frame)
hoop_rect = None  # (x1, y1, x2, y2)

prev_hand_state = "open"  # "open" or "fist"
last_shot_time = 0
shot_cooldown = 0.7  # seconds

# -----------------------------
# Helper functions
# -----------------------------
def fingers_up(hand_landmarks, image_width, image_height):
    """
    Very rough check: count how many fingers are "up".
    We'll use y-coordinates relative to wrist and MCP joints.
    This is not perfect but OK for a simple project.
    """
    # Landmarks index reference:
    # 0: wrist
    # 4: thumb tip
    # 8: index tip
    # 12: middle tip
    # 16: ring tip
    # 20: pinky tip

    # Convert to pixels
    lm = hand_landmarks.landmark
    def to_px(i):
        return int(lm[i].x * image_width), int(lm[i].y * image_height)

    wrist_x, wrist_y = to_px(0)

    tips = [4, 8, 12, 16, 20]
    mcp = [2, 5, 9, 13, 17]  # base joints

    up_count = 0
    for tip_idx, mcp_idx in zip(tips, mcp):
        tip_x, tip_y = to_px(tip_idx)
        mcp_x, mcp_y = to_px(mcp_idx)

        # For simplicity: if tip is above its MCP (smaller y) → finger up
        if tip_y < mcp_y:
            up_count += 1

    return up_count

def get_hand_center(hand_landmarks, image_width, image_height):
    xs = [lm.x * image_width for lm in hand_landmarks.landmark]
    ys = [lm.y * image_height for lm in hand_landmarks.landmark]
    cx = int(sum(xs) / len(xs))
    cy = int(sum(ys) / len(ys))
    return cx, cy

# -----------------------------
# OpenCV video loop
# -----------------------------
cap = cv2.VideoCapture(0)  # 0 = default webcam

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Main loop
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # mirror image
    h, w, _ = frame.shape

    # Define hoop rectangle once (e.g., on right side)
    if hoop_rect is None:
        hoop_width = 100
        hoop_height = 80
        x2 = w - 50
        x1 = x2 - hoop_width
        y1 = int(h * 0.3)
        y2 = y1 + hoop_height
        hoop_rect = (x1, y1, x2, y2)

    # Convert frame to RGB for MediaPipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    hand_state = prev_hand_state
    hand_center = None

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw landmarks (optional)
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

            # Get hand center
            hand_center = get_hand_center(hand_landmarks, w, h)

            # Check fingers up
            up_count = fingers_up(hand_landmarks, w, h)

            # Simple rule:
            # Many fingers up => "open", few => "fist"
            if up_count >= 3:
                hand_state = "open"
            else:
                hand_state = "fist"

            # Only track first hand
            break

    # -----------------------------
    # Shooting logic
    # -----------------------------
    current_time = time.time()

    if not ball_in_flight:
        # If ball not in flight, attach to hand center if visible
        if hand_center is not None:
            if ball_pos is None:
                ball_pos = np.array(hand_center, dtype=float)
            else:
                # Smooth follow
                ball_pos = ball_pos * 0.5 + np.array(hand_center) * 0.5
        else:
            # No hand detected: keep ball where it is
            if ball_pos is None:
                # Put ball in middle bottom if never created
                ball_pos = np.array([w // 4, h // 2], dtype=float)

        # Detect gesture transition: open -> fist = shoot
        if prev_hand_state == "open" and hand_state == "fist":
            if current_time - last_shot_time > shot_cooldown and hand_center is not None:
                ball_in_flight = True
                last_shot_time = current_time

                # Give ball an initial velocity towards hoop
                hx, hy = hand_center
                hoop_x = (hoop_rect[0] + hoop_rect[2]) // 2
                hoop_y = (hoop_rect[1] + hoop_rect[3]) // 2

                dir_vec = np.array([hoop_x - hx, hoop_y - hy], dtype=float)
                norm = np.linalg.norm(dir_vec)
                if norm == 0:
                    norm = 1
                dir_vec /= norm

                power = 20  # tweak for speed
                ball_vel = dir_vec * power

    else:
        # Ball in flight: update position
        ball_pos += ball_vel
        # Apply gravity (downwards)
        ball_vel[1] += gravity

        # Check if ball goes off screen
        x, y = ball_pos
        if x < 0 or x > w or y > h:
            # Reset
            ball_in_flight = False
            ball_pos = None

        # Check if ball passes through hoop
        if hoop_rect is not None and ball_pos is not None:
            x1, y1, x2, y2 = hoop_rect
            if x1 < x < x2 and y1 < y < y2:
                score += 1
                print("Score!", score)
                # Reset ball after scoring
                ball_in_flight = False
                ball_pos = None

    prev_hand_state = hand_state

    # -----------------------------
    # Draw hoop, ball, UI
    # -----------------------------
    # Hoop
    x1, y1, x2, y2 = hoop_rect
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 128, 255), 3)
    cv2.putText(frame, "HOOP", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 128, 255), 2)

    # Ball
    if ball_pos is not None:
        bx, by = int(ball_pos[0]), int(ball_pos[1])
        cv2.circle(frame, (bx, by), ball_radius, (0, 255, 0), -1)

    # Score text
    cv2.putText(frame, f"Score: {score}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    # Hand state text
    cv2.putText(frame, f"Hand: {hand_state}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 255, 0), 2)

    cv2.putText(frame, "Open hand = hold ball | Fist = shoot",
                (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)

    cv2.imshow("Hand Basketball", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
