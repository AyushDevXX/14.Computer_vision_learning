import cv2
from mediapipe.python.solutions.hands import Hands
from mediapipe.python.solutions.hands import HAND_CONNECTIONS
from mediapipe.python.solutions import drawing_utils as mpDraw
import time

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("video capture nahi hoo rahi hai ")
    exit()

hands = Hands()  # hands class ka object banaao

prev_time = 0
curr_time = 0

while True:
    
    success, img = cap.read()

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)
    try:
        print(len(results.multi_hand_landmarks))
    except:
        print("this is none")

    if(results.multi_hand_landmarks):
        for handLms in results.multi_hand_landmarks:
            for hand_id, hand_lm in enumerate(handLms.landmark):
                # print(f"hand_id  {hand_id}, hand_lm --> {hand_lm}")
                height, width, channel = img.shape
                cx, cy = int(width* hand_lm.x), int(height* hand_lm.y)
                print(f"hand_id : {hand_id}, cx: {cx}, cy: {cy}")
                # if hand_id == 0:
                #     cv2.circle(img, (cx, cy), 15, (255, 0, 255), cv2.FILLED)
                cv2.circle(img, (cx, cy), 10, (255, 0, 255), cv2.FILLED)

            mpDraw.draw_landmarks(img, handLms, HAND_CONNECTIONS)

    if not success: 
        print("frame nahi mil raha hai")

    curr_time = time.time()
    fps = 1/(curr_time - prev_time)
    prev_time = curr_time

    cv2.putText(img, str(int(fps)), (10, 70), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 255), 3)

    cv2.imshow("image", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


