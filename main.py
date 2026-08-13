#mediapipe gives us 21 specific landmarks/points on hands 
#index fingertip (reuired here for drawing) being the 8th

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Load the hand-landmarker model
#this basically tell the landmarked which trained model to load
base_options = python.BaseOptions(
    model_asset_path="hand_landmarker.task"
)

# Configure the hand detector
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

# Actually creates the hand detector
detector = vision.HandLandmarker.create_from_options(options)


# Open the webcam
cap = cv2.VideoCapture(0)

canvas=None #this will eventually contain only our drawing
prev_point=None #remembers where the fingertip was in the previous frame

while True:

    # Read one frame from the webcam
    success, frame = cap.read()

    if not success:
        print("Could not access camera")
        break

    #flip the image to make it behave like a mirror
    frame=cv2.flip(frame,1) #1 means flip horizontally

    #ger frame dimensions
    h, w, _=frame.shape

    #create black canvas once
    if canvas is None:
        canvas=frame.copy()
        canvas[:]=0

    #openCV user bgr , mediapipr expects rgb
    rgb_frame=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

    #convert openCv image to mediapipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB, #SRGB tells MediaPipe what color format the image uses.
        data=rgb_frame
    )

    #ask mediapipe to detect the hand
    results=detector.detect(mp_image)

    #check whether a hand was detecteed
    if results.hand_landmarks:
        hand=results.hand_landmarks[0]#mediapipe can detect multiple hands , however we're interseted in only 1. This tells to accept only the first detected hand
        index_tip=hand[8]
        index_dip=hand[7]

        #check whether index finger is up
        index_up = index_tip.y < index_dip.y

        #convert normal coordinates to pixels
        x=int(index_tip.x *w)
        y=int(index_tip.y *h)

        if index_up==True:
        #draw a line from previus point to current point
            if prev_point is not None:
                cv2.line(
                    canvas,
                    prev_point,
                    (x,y),
                    (0,255,0),
                    5
                )

            #update previous point
            prev_point=(x,y)

        else:
            prev_point=None

        #draw a circle at the fingertip
        #cv2.circle( WHERE, CENTER, SIZE, COLOR, FILL )
        cv2.circle(
            frame,
            (x,y),
            10,
            (0,255,0), #(blue, green, red)
            -1 #fill the circle completely
        )

    else:
        # Reset when hand disappears
        previous_point = None

    #combine web cam and drawing
    output=cv2.add(frame, canvas)

    # Display
    cv2.imshow("Air Canvas", output)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# Release the webcam
cap.release()

# Close all OpenCV windows
cv2.destroyAllWindows()