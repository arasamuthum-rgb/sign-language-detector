import cv2
import mediapipe as mp
import math
import numpy as np
import os
from datetime import datetime

# ================= CONSTANTS & STYLING =================
COLOR_PRIMARY = (255, 191, 0)    # Deep Sky Blue
COLOR_SECONDARY = (0, 255, 127)  # Spring Green
COLOR_TEXT = (255, 255, 255)     # White
COLOR_BG_BUTTON = (50, 50, 50)   # Dark Gray
FONT = cv2.FONT_HERSHEY_TRIPLEX

# ================= HAND DETECTOR CLASS =================
class HandDetector:
    def __init__(self, mode=False, maxHands=1, detectionCon=0.7, trackCon=0.5):
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )
        self.mpDraw = mp.solutions.drawing_utils

    def findHands(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)

        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)
        return img

    def findPosition(self, img, handNo=0, draw=True):
        self.lmList = []
        if self.results.multi_hand_landmarks:
            myHand = self.results.multi_hand_landmarks[handNo]
            h, w, c = img.shape
            for id, lm in enumerate(myHand.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                self.lmList.append([id, cx, cy])
                if draw:
                    cv2.circle(img, (cx, cy), 5, COLOR_PRIMARY, cv2.FILLED)
        return self.lmList

# ================= HELPER FUNCTIONS =================
def calculate_distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

def draw_styled_box(img, x_min, y_min, x_max, y_max, label):
    # Draw Fancy Corner Box
    thick = 4
    length = 20
    
    # Corners
    # Top Left
    cv2.line(img, (x_min, y_min), (x_min + length, y_min), COLOR_PRIMARY, thick)
    cv2.line(img, (x_min, y_min), (x_min, y_min + length), COLOR_PRIMARY, thick)
    # Top Right
    cv2.line(img, (x_max, y_min), (x_max - length, y_min), COLOR_PRIMARY, thick)
    cv2.line(img, (x_max, y_min), (x_max, y_min + length), COLOR_PRIMARY, thick)
    # Bottom Left
    cv2.line(img, (x_min, y_max), (x_min + length, y_max), COLOR_PRIMARY, thick)
    cv2.line(img, (x_min, y_max), (x_min, y_max - length), COLOR_PRIMARY, thick)
    # Bottom Right
    cv2.line(img, (x_max, y_max), (x_max - length, y_max), COLOR_PRIMARY, thick)
    cv2.line(img, (x_max, y_max), (x_max, y_max - length), COLOR_PRIMARY, thick)

    # Full Box (Thin)
    cv2.rectangle(img, (x_min, y_min), (x_max, y_max), COLOR_PRIMARY, 1)

    # Label Background
    (w, h), _ = cv2.getTextSize(label, FONT, 0.8, 2)
    cv2.rectangle(img, (x_min, y_min - 35), (x_min + w + 10, y_min), COLOR_PRIMARY, cv2.FILLED)
    
    # Label Text
    cv2.putText(img, label, (x_min + 5, y_min - 8), FONT, 0.8, (0,0,0), 2)

# ================= LOGIC: NUMBERS =================
def get_number_sign(lmList):
    if not lmList: return None

    # Landmarks
    thumb_tip, thumb_ip = lmList[4], lmList[3]
    index_tip, index_pip = lmList[8], lmList[6]
    middle_tip, middle_pip = lmList[12], lmList[10]
    ring_tip, ring_pip = lmList[16], lmList[14]
    pinky_tip, pinky_pip = lmList[20], lmList[18]

    # Check Extensions (Y-axis for fingers, distance for thumb)
    # Note: For vertical hand, Y tip < Y pip means extended (up)
    index_up = index_tip[2] < index_pip[2]
    middle_up = middle_tip[2] < middle_pip[2]
    ring_up = ring_tip[2] < ring_pip[2]
    pinky_up = pinky_tip[2] < pinky_pip[2]

    # Helper for Touching
    def is_touching(tip1, tip2, threshold=50):
        return calculate_distance((tip1[1], tip1[2]), (tip2[1], tip2[2])) < threshold

    # 1. SPECIAL TOUCHING SIGNS (0, 6, 7, 8, 9)
    # 0: Thumb & Index Touch (O Shape)
    if is_touching(thumb_tip, index_tip):
        if not middle_up and not ring_up and not pinky_up: return "0"
        if middle_up and ring_up and pinky_up: return "9" # F Shape in ASL is 9 in Numbers

    # 6: Thumb & Pinky Touch
    if is_touching(thumb_tip, pinky_tip): return "6"
    
    # 7: Thumb & Ring Touch
    if is_touching(thumb_tip, ring_tip): return "7"
    
    # 8: Thumb & Middle Touch
    if is_touching(thumb_tip, middle_tip): return "8"

    # 2. COUNTING SIGNS (1, 2, 3, 4, 5)
    # 1: Index Only
    if index_up and not middle_up and not ring_up and not pinky_up: return "1"

    # 2: Index + Middle
    if index_up and middle_up and not ring_up and not pinky_up:
        # Check Thumb for 3 (ASL) vs 2
        # 3 has thumb extended. 2 has thumb tucked.
        
        # Scaling factor based on hand size (Wrist to Middle MCP)
        # Note: 0 is Wrist, 9 is Middle MCP. 
        hand_size = calculate_distance((lmList[0][1], lmList[0][2]), (lmList[9][1], lmList[9][2]))
        
        # Distance Thumb Tip to Pinky MCP (17)
        thumb_pinky_dist = calculate_distance((thumb_tip[1], thumb_tip[2]), (lmList[17][1], lmList[17][2]))

        # If Thumb is far from Pinky MCP, it's 3. If close, it's 2.
        # Threshold: 0.6 * hand_size is a robust heuristic.
        if thumb_pinky_dist > hand_size * 0.6: 
            return "3"
        return "2"

    # 3 (Euro): Index + Middle + Ring (Also ASL 6/W context dependent? No, W is Index+Middle+Ring)
    # In Number mode, W is 3 (Euro) or 6 (Chinese counting? No).
    # Standard American Counting uses Thumb for 3.
    # We will allow W shape as 3 for convenience.
    if index_up and middle_up and ring_up and not pinky_up: return "3"

    # 4: All 4 fingers
    if index_up and middle_up and ring_up and pinky_up:
        if is_touching(thumb_tip, lmList[13], 60) or is_touching(thumb_tip, lmList[17], 60):
            return "4"
        return "5" # Open palm is 5

    return "?"

# ================= LOGIC: ALPHABETS =================
def get_alphabet_sign(lmList):
    if not lmList: return None

    # --- LANDMARKS ---
    wrist = lmList[0]
    thumb_tip, thumb_ip, thumb_mcp = lmList[4], lmList[3], lmList[2]
    index_tip, index_dip, index_pip, index_mcp = lmList[8], lmList[7], lmList[6], lmList[5]
    middle_tip, middle_dip, middle_pip, middle_mcp = lmList[12], lmList[11], lmList[10], lmList[9]
    ring_tip, ring_dip, ring_pip, ring_mcp = lmList[16], lmList[15], lmList[14], lmList[13]
    pinky_tip, pinky_dip, pinky_pip, pinky_mcp = lmList[20], lmList[19], lmList[18], lmList[17]

    # --- HELPERS ---
    def dist(p1, p2):
        return calculate_distance((p1[1], p1[2]), (p2[1], p2[2]))

    hand_size = dist(wrist, middle_mcp)
    
    def is_touching(p1, p2, thresh=0.25):
        return dist(p1, p2) < hand_size * thresh

    def is_extended(tip, pip, mcp):
        # Finger is extended if Tip is further from Wrist than PIP and PIP is further than MCP
        d_tip = dist(tip, wrist)
        d_pip = dist(pip, wrist)
        d_mcp = dist(mcp, wrist)
        return d_tip > d_pip > d_mcp

    def is_curled(tip, mcp):
        # Tip is close to its own knuckle
        return dist(tip, mcp) < hand_size * 0.8

    # Finger Extensions
    idx_ext = is_extended(index_tip, index_pip, index_mcp)
    mid_ext = is_extended(middle_tip, middle_pip, middle_mcp)
    rng_ext = is_extended(ring_tip, ring_pip, ring_mcp)
    pnk_ext = is_extended(pinky_tip, pinky_pip, pinky_mcp)
    
    # --- ORIENTATION (Up, Side, Down) ---
    # Vector from Wrist to Middle MCP
    vec_y = wrist[2] - middle_mcp[2] # Positive if pointing up (y decreases upwards)
    vec_x = middle_mcp[1] - wrist[1] # Positive if pointing right
    
    is_upright = vec_y > hand_size * 0.5
    is_downward = vec_y < -hand_size * 0.5
    is_sideways = abs(vec_x) > hand_size * 0.6 and abs(vec_y) < hand_size * 0.5

    # --- LOGIC SECTIONS ---

    # 1. CIRCLE DETECTION (O, C)
    tips_touching_thumb = sum([is_touching(thumb_tip, t, 0.3) for t in [index_tip, middle_tip, ring_tip, pinky_tip]])
    if tips_touching_thumb >= 3:
        return "O"
    
    # C detection: Fingers curved but not touching thumb, forming an open arc
    if not idx_ext and not mid_ext and not rng_ext and not pnk_ext:
        d_th_idx = dist(thumb_tip, index_tip)
        if hand_size * 0.5 < d_th_idx < hand_size * 1.5:
             # Check if finger tips are roughly aligned vertically
             if abs(index_tip[1] - pinky_tip[1]) < hand_size * 0.8:
                 return "C"

    # 2. FIST GROUP (A, E, S, T, N, M) - All fingers down
    if not (idx_ext or mid_ext or rng_ext or pnk_ext):
        # E: All tips very close to MCPs
        if all(dist(t, m) < hand_size * 0.4 for t, m in [(index_tip, index_mcp), (middle_tip, middle_mcp)]):
            return "E"
        # S: Thumb across fingers (over middle mcp)
        if thumb_tip[1] > middle_mcp[1] and dist(thumb_tip, middle_pip) < hand_size * 0.5:
            return "S"
        # T: Thumb between Index and Middle
        if index_mcp[1] < thumb_tip[1] < middle_mcp[1]:
            return "T"
        # N: Thumb between Middle and Ring
        if middle_mcp[1] < thumb_tip[1] < ring_mcp[1]:
            return "N"
        # M: Thumb between Ring and Pinky
        if ring_mcp[1] < thumb_tip[1] < pinky_mcp[1]:
            return "M"
        # A: Thumb on the far side (Left for right hand)
        return "A"

    # 3. SIDEWAY / DOWNWARD SIGNS (G, H, P, Q)
    if is_sideways or is_downward:
        # G: Index points side
        if idx_ext and not (mid_ext or rng_ext or pnk_ext):
            return "P" if is_downward else "G"
        # H: Index + Middle point side
        if idx_ext and mid_ext and not (rng_ext or pnk_ext):
            return "Q" if is_downward else "H"

    # 4. SINGLE / MULTI EXTENDED (D, I, L, Y, U, V, W, F, B, K, R, X)
    
    # B: All 4 up, Thumb tucked
    if idx_ext and mid_ext and rng_ext and pnk_ext:
        return "B"
    
    # F: Index + Thumb touch, others up
    if is_touching(thumb_tip, index_tip, 0.25) and mid_ext and rng_ext and pnk_ext:
        return "F"
    
    # W: 1, 2, 3 up
    if idx_ext and mid_ext and rng_ext and not pnk_ext:
        return "W"
    
    # V / U / R / K (Index + Middle Up)
    if idx_ext and mid_ext and not (rng_ext or pnk_ext):
        d_tips = dist(index_tip, middle_tip)
        # K: Thumb touches middle knuckle
        if is_touching(thumb_tip, middle_pip, 0.3): return "K"
        # R: Crossed (Index tip is "inside" middle tip relative to thumb side)
        if index_tip[1] > middle_tip[1]: return "R"
        # U / V
        return "U" if d_tips < hand_size * 0.3 else "V"

    # L / D / X (Index Up)
    if idx_ext and not (mid_ext or rng_ext or pnk_ext):
        # L: Thumb out
        if dist(thumb_tip, index_mcp) > hand_size * 0.8: return "L"
        # X: Hooked (Tip close to PIP/Knuckle)
        if dist(index_tip, index_mcp) < hand_size * 0.7: return "X"
        # D: Pointing Up
        return "D"

    # I / Y / J (Pinky Up)
    if pnk_ext and not (idx_ext or mid_ext or rng_ext):
        # Y: Thumb and Pinky out
        if dist(thumb_tip, index_mcp) > hand_size * 0.8: return "Y"
        # J: Static J looks like I but maybe slightly tilted? Often J = I.
        return "I"

    return "A"


# ================= APP STATE & UI =================
# Global State
APP_MODE = "MENU" # MENU, NUMBERS, ALPHABETS

# ---- Transcript State ----
transcript = ""          # The accumulated text
current_sign = None      # Sign seen on the last frame (for streak tracking)
sign_streak = 0          # How many consecutive frames current_sign has held
CONFIRM_FRAMES = 15      # Frames a sign must be held steady before it's "typed"
                          # (~0.5s at 30fps; raise for stricter, lower for faster)

def save_transcript(text):
    """Write the transcript to a timestamped .txt file in a transcripts/ folder."""
    if not text.strip():
        print("⚠️  Transcript is empty, nothing to save.")
        return
    os.makedirs("transcripts", exist_ok=True)
    filename = os.path.join("transcripts", f"transcript_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
    with open(filename, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"💾 Saved transcript to {filename}")

def draw_progress_bar(img, x_min, y_max, x_max, ratio):
    """Small bar under the hand box showing how close the current sign is to being 'typed'."""
    h = img.shape[0]
    ratio = max(0.0, min(1.0, ratio))
    bar_y1 = min(h - 4, y_max + 8)
    bar_y2 = min(h - 1, y_max + 18)
    cv2.rectangle(img, (x_min, bar_y1), (x_max, bar_y2), COLOR_BG_BUTTON, cv2.FILLED)
    fill_x = int(x_min + (x_max - x_min) * ratio)
    cv2.rectangle(img, (x_min, bar_y1), (fill_x, bar_y2), COLOR_SECONDARY, cv2.FILLED)
    cv2.rectangle(img, (x_min, bar_y1), (x_max, bar_y2), COLOR_TEXT, 1)

def draw_transcript_bar(img, text):
    """Bottom bar showing the live transcript plus key hints."""
    h, w = img.shape[:2]
    bar_h = 90
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (20, 20, 20), cv2.FILLED)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
    cv2.rectangle(img, (0, h - bar_h), (w, h), COLOR_PRIMARY, 2)

    cv2.putText(img, "TRANSCRIPT   [SPACE]=space  [BACKSPACE]=delete  [C]=clear  [S]=save",
                (20, h - bar_h + 26), FONT, 0.5, COLOR_SECONDARY, 1)

    # Trim from the left so the text always fits, keeping the most recent characters visible
    max_width = w - 40
    shown = text
    (tw, _), _ = cv2.getTextSize(shown, FONT, 0.9, 2)
    while tw > max_width and len(shown) > 1:
        shown = shown[1:]
        (tw, _), _ = cv2.getTextSize(shown, FONT, 0.9, 2)
    if shown != text:
        shown = "..." + shown

    cv2.putText(img, shown + "_", (20, h - 20), FONT, 0.9, COLOR_TEXT, 2)

def mouse_callback(event, x, y, flags, param):
    global APP_MODE
    
    if event == cv2.EVENT_LBUTTONDOWN:
        if APP_MODE == "MENU":
            # Check Buttons
            # Btn 1: Numbers (Center-Left)
            if 100 < x < 540 and 300 < y < 420:
                APP_MODE = "NUMBERS"
            # Btn 2: Alphabets (Center-Right)
            if 740 < x < 1180 and 300 < y < 420:
                APP_MODE = "ALPHABETS"
                
        elif APP_MODE in ["NUMBERS", "ALPHABETS"]:
            # Back Button (Top Left)
            if 20 < x < 150 and 20 < y < 80:
                APP_MODE = "MENU"

def draw_menu(img):
    img[:] = (30, 30, 30) # Dark Background
    
    # Title
    cv2.putText(img, "SIGN LANGUAGE DETECTOR", (280, 150), FONT, 1.5, COLOR_PRIMARY, 3)
    cv2.putText(img, "AI", (500, 200), FONT, 0.8, COLOR_SECONDARY, 1)

    # Button 1: Numbers
    cv2.rectangle(img, (100, 300), (540, 420), COLOR_BG_BUTTON, cv2.FILLED)
    cv2.rectangle(img, (100, 300), (540, 420), COLOR_PRIMARY, 3)
    cv2.putText(img, "NUMBERS (0-9)", (140, 375), FONT, 1.2, COLOR_TEXT, 2)

    # Button 2: Alphabets
    cv2.rectangle(img, (740, 300), (1180, 420), COLOR_BG_BUTTON, cv2.FILLED)
    cv2.rectangle(img, (740, 300), (1180, 420), COLOR_SECONDARY, 3)
    cv2.putText(img, "ALPHABETS", (820, 375), FONT, 1.2, COLOR_TEXT, 2)

def draw_overlay(img, mode_name):
    # Back Button
    cv2.rectangle(img, (20, 20), (150, 80), COLOR_BG_BUTTON, cv2.FILLED)
    cv2.rectangle(img, (20, 20), (150, 80), (200, 200, 200), 2)
    cv2.putText(img, "< BACK", (35, 60), FONT, 0.7, COLOR_TEXT, 2)
    
    # Mode Title
    cv2.putText(img, f"MODE: {mode_name}", (900, 60), FONT, 1, COLOR_PRIMARY, 2)

# ================= MAIN =================
def main():
    global APP_MODE, transcript, current_sign, sign_streak
    
    # Camera Setup
    camera_indices = [0] # Default preference
    cap = None
    for idx in camera_indices:
        temp_cap = cv2.VideoCapture(idx)
        if temp_cap.isOpened():
            cap = temp_cap
            print(f"✅ Camera {idx}")
            break
        temp_cap.release()
    
    if not cap:
        print("❌ No Camera")
        return

    cap.set(3, 1280)
    cap.set(4, 720)

    # Detector
    detector = HandDetector(maxHands=1)

    # Window
    cv2.namedWindow("Sign Detector")
    cv2.setMouseCallback("Sign Detector", mouse_callback)

    print("Running...")

    while True:
        success, img = cap.read()
        if not success: break
        
        img = cv2.flip(img, 1)

        if APP_MODE == "MENU":
            draw_menu(img)
            
        else: # NUMBERS or ALPHABETS
            img = detector.findHands(img, draw=True) # Draw landmarks
            lmList = detector.findPosition(img, draw=False)
            
            sign_val = "?"
            label_color = COLOR_PRIMARY
            
            if lmList:
                # Logic Switch
                if APP_MODE == "NUMBERS":
                    sign_val = get_number_sign(lmList)
                    label_color = COLOR_PRIMARY
                else:
                    sign_val = get_alphabet_sign(lmList)
                    label_color = COLOR_SECONDARY

                # ---- Stability tracking: only "type" a sign once it's held steady ----
                if sign_val == current_sign:
                    sign_streak += 1
                else:
                    current_sign = sign_val
                    sign_streak = 1

                is_valid_candidate = sign_val not in (None, "", "?")

                if sign_streak == CONFIRM_FRAMES and is_valid_candidate:
                    transcript += sign_val

                # Draw Box
                x_coords = [lm[1] for lm in lmList]
                y_coords = [lm[2] for lm in lmList]
                min_x, max_x = min(x_coords), max(x_coords)
                min_y, max_y = min(y_coords), max(y_coords)
                
                # Padding
                min_x, min_y = max(0, min_x-20), max(0, min_y-20)
                max_x, max_y = min(1280, max_x+20), min(720, max_y+20)
                
                draw_styled_box(img, min_x, min_y, max_x, max_y, f"{sign_val}")

                # Progress bar: fills up as the hold builds toward being committed
                if is_valid_candidate and sign_streak < CONFIRM_FRAMES:
                    draw_progress_bar(img, min_x, max_y, max_x, sign_streak / CONFIRM_FRAMES)
            else:
                # Hand left the frame -> reset the streak so the next sign starts fresh
                current_sign = None
                sign_streak = 0

            draw_overlay(img, APP_MODE)
            draw_transcript_bar(img, transcript)

        cv2.imshow("Sign Detector", img)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == 32:                     # SPACE -> add a space
            transcript += " "
        elif key in (8, 127):               # BACKSPACE -> delete last character
            transcript = transcript[:-1]
        elif key in (ord('c'), ord('C')):   # C -> clear transcript
            transcript = ""
        elif key in (ord('s'), ord('S')):   # S -> save transcript to file
            save_transcript(transcript)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
