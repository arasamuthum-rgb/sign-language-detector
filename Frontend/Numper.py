import cv2
import mediapipe as mp
import math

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
        self.tipIds = [4, 8, 12, 16, 20] # Thumb, Index, Middle, Ring, Pinky tips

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
                    cv2.circle(img, (cx, cy), 5, (255, 0, 0), cv2.FILLED)
        return self.lmList

    def fingersUp(self):
        fingers = []
        if len(self.lmList) == 0:
            return fingers

        # Thumb (Check if tip is to the right/left of IP joint depending on hand)
        # Assuming right hand for simplicity or general check: x-coord comparison works for open palm
        # Better: compare tip with knuckle (MCP) or IP joint.
        # For this logic, we'll simple check if thumb tip is "extended" out. 
        # But for ASL numbers, we rely more on specific touches.
        
        # We will use specific logic in the main loop for numbers, 
        # but a generic "is extended" helper is useful.
        
        # Thumb: 4 is tip, 3 is IP, 2 is MCP. 
        # Checking logic relative to x position is tricky with rotation.
        # Simple heuristic: compare distance of tip to pinky base (0) vs IP to pinky base?
        # Standard logic: if tip.x < ip.x (right hand palm facing in)
        
        # Let's stick to simple y-axis checks for fingers 2-5
        # Index
        if self.lmList[8][2] < self.lmList[6][2]:
            fingers.append(1)
        else:
            fingers.append(0)
        # Middle
        if self.lmList[12][2] < self.lmList[10][2]:
            fingers.append(1)
        else:
            fingers.append(0)
        # Ring
        if self.lmList[16][2] < self.lmList[14][2]:
            fingers.append(1)
        else:
            fingers.append(0)
        # Pinky
        if self.lmList[20][2] < self.lmList[18][2]:
            fingers.append(1)
        else:
            fingers.append(0)
            
        return fingers

def calculate_distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

def get_sign(lmList, nose_tip_id=0):
    if len(lmList) == 0:
        return None

    # Finger Tips
    thumb_tip = lmList[4]
    index_tip = lmList[8]
    middle_tip = lmList[12]
    ring_tip = lmList[16]
    pinky_tip = lmList[20]

    # Knuckles / PIP Joints (for checking if curled)
    index_pip = lmList[6]
    middle_pip = lmList[10]
    ring_pip = lmList[14]
    pinky_pip = lmList[18]

    # Helper to check if finger is curled (Tip below PIP)
    # Note: Using Y coord (0 is top). Higher Y means lower on screen.
    def is_extended(tip_idx, pip_idx):
        return lmList[tip_idx][2] < lmList[pip_idx][2] # Tip above PIP
        
    index_up = is_extended(8, 6)
    middle_up = is_extended(12, 10)
    ring_up = is_extended(16, 14)
    pinky_up = is_extended(20, 18)
    
    # Thumb logic is complex, often depends on x-axis. 
    # Helper for fingers touching thumb
    def is_touching(tip1, tip2, threshold=40):
        return calculate_distance((tip1[1], tip1[2]), (tip2[1], tip2[2])) < threshold

    # ASL Number Logic
    
    # 0: Thumb and index touching (O shape), others curled. 
    # Or just relaxed O hand. usually 0 is all curled except thumb/index making circle? 
    # Standard: Thumb & Index touch, Middle/Ring/Pinky extended is 9.
    # 0: Thumb & Index touch, Middle/Ring/Pinky curled.
    if is_touching(thumb_tip, index_tip):
        if not middle_up and not ring_up and not pinky_up:
            return "0"
        if middle_up and ring_up and pinky_up:
            return "9" # F shape

    # 6: Thumb and Pinky touch, others extended
    if is_touching(thumb_tip, pinky_tip):
        if index_up and middle_up and ring_up:
            return "6"
            
    # 7: Thumb and Ring touch, others extended
    if is_touching(thumb_tip, ring_tip):
        if index_up and middle_up and pinky_up: 
             # Note: sometimes pinky is hard to keep up with ring down
             return "7"
    
    # 8: Thumb and Middle touch, others extended
    if is_touching(thumb_tip, middle_tip):
        if index_up and ring_up and pinky_up:
            return "8"
    
    # Count Extended Fingers for 1, 2, 3, 4, 5
    
    # 1: Index up, others curled. (Thumb usually curled across fingers)
    if index_up and not middle_up and not ring_up and not pinky_up:
        # Check thumb? Usually doesn't matter much if thumb is tucked or floating, 
        # but for robustness verify thumb isn't "up" in a "L" shape.
        return "1"
        
    # 2: Index + Middle up (V shape)
    if index_up and middle_up and not ring_up and not pinky_up:
        return "2"
        
    # 3: Thumb + Index + Middle up (ASL 3). 
    # Note: Regular counting 3 is Index+Middle+Ring. ASL 3 uses Thumb.
    # Let's check Thumb position. Thumb "Up" is hard to define by Y alone.
    # Check if thumb is extended away from palm.
    # Simple check for ASL 3: Index, Middle up. Ring, Pinky down. Thumb extended.
    # But wait, 2 is also Index, Middle up. The difference is the Thumb.
    # For 2, thumb is curled or tucked. For 3, thumb is out.
    if index_up and middle_up and not ring_up and not pinky_up:
        # Differentiate 2 and 3 based on thumb
        # For 3, thumb tip is usually far from pinky base
        # For 2, thumb tip is closer to palm center?
        pass # Handle in specific 3 check below
        
    # Let's refine 1-5
    
    if not index_up and not middle_up and not ring_up and not pinky_up:
         # Could be 'S' (fist), 'A', 'E', 'M', 'N', 'T'. 
         # '0' is also all curled if viewed from specific angle? No, 0 needs gap.
         return "-" # Fist / Unknown
         
    # 4: Index, Middle, Ring, Pinky up. Thumb tucked.
    if index_up and middle_up and ring_up and pinky_up:
         # Check if thumb is tucked? Usually if thumb is out it's 5.
         # Distance thumb tip to palm center or index_mcp?
         # If thumb is explicitly folded in, it's 4.
         if is_touching(thumb_tip, lmList[17], threshold=60) or is_touching(thumb_tip, lmList[13], threshold=60): # close to ring/pinky base
             return "4"
         else:
             return "5"

    # Specific check for 3 (Index, Middle, Thumb extended)
    if index_up and middle_up and not ring_up and not pinky_up:
        # To distinguish 2 (Thumb tucked) vs 3 (Thumb extended):
        # Check distance from Thumb Tip (4) to Pinky MCP (17).
        # If Thumb is tucked (2), it should be close to Pinky MCP.
        # If Thumb is extended (3), it should be far.
        
        # We need a scale-invariant threshold. Use distance of Index MCP(5) to Pinky MCP(17) or Wrist(0) to Index MCP(5).
        # Wrist(0) to Index MCP(5) is a good proxy for hand size.
        hand_size = calculate_distance((lmList[0][1], lmList[0][2]), (lmList[5][1], lmList[5][2]))
        
        thumb_pinky_dist = calculate_distance((thumb_tip[1], thumb_tip[2]), (lmList[17][1], lmList[17][2]))
        
        # If thumb tip is within 1.0x hand_size of pinky base, it's likely tucked? 
        # Actually, when tucked, it's very close (< 0.5 maybe). 
        # When extended, it's strictly > tucked distance.
        
        if thumb_pinky_dist > hand_size * 0.5: # Relaxed threshold from 0.8
             return "3"
        else:
             return "2"

    # Alternative 3: European Style (Index, Middle, Ring up)
    if index_up and middle_up and ring_up and not pinky_up:
        return "3"
    # If we failed to catch it above:
    # If Index and Middle are Up, checks implied 2 or 3.
    
    return None

# ================= MAIN =================
def main():
    detector = HandDetector(maxHands=1)
    
    # Try different camera indices if 0 fails
    camera_indices = [1]
    cap = None
    
    for idx in camera_indices:
        print(f"Attempting to open camera index {idx}...")
        temp_cap = cv2.VideoCapture(idx)
        if temp_cap.isOpened():
            cap = temp_cap
            print(f"✅ Camera index {idx} opened successfully.")
            break
        else:
            temp_cap.release()
            
    if cap is None:
        print("❌ Could not open any camera. Please check your webcam connection.")
        return

    cap.set(3, 1280) # Width
    cap.set(4, 720)  # Height

    print("Starting Sign Number Detection...")
    print("Press 'q' or 'Q' to exit.")

    while True:
        success, img = cap.read()
        if not success:
            print("Failed to read frame.")
            continue
            
        img = cv2.flip(img, 1) # Mirror image for ease of use
        
        img = detector.findHands(img)
        lmList = detector.findPosition(img, draw=False)
        
        sign_text = ""
        
        if len(lmList) != 0:
            sign = get_sign(lmList)
            if sign:
                sign_text = f"Number: {sign}"
                
                # Draw Box around hand (Bounding Rect)
                x_coords = [lm[1] for lm in lmList]
                y_coords = [lm[2] for lm in lmList]
                min_x, max_x = min(x_coords), max(x_coords)
                min_y, max_y = min(y_coords), max(y_coords)
                
                cv2.rectangle(img, (min_x - 20, min_y - 20), (max_x + 20, max_y + 20), (0, 255, 0), 2)
                
                # Display Text
                cv2.putText(img, sign_text, (min_x - 20, min_y - 50),
                            cv2.FONT_HERSHEY_PLAIN, 3, (0, 255, 0), 3)
        
        cv2.imshow("Sign Number Detection", img)
        
        key = cv2.waitKey(1)
        if key == ord('q') or key == ord('Q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
