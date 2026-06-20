import cv2
import os

os.makedirs("dataset" , exist_ok=True)

cam = cv2.VideoCapture(0)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

user_id = input("Enter Student ID:-")
count = 0

while True:
    ret , frame = cam.read()
    
    if not ret:
        break
    
    gray = cv2.cvtColor(frame , cv2.COLOR_BGR2GRAY) 
    
    faces = face_cascade.detectMultiScale ( gray , 1.3 , 5 )
    
    for (x , y , w , h ) in faces:
        
        count +=1
        
        face = gray[y: y+h, x:x+w]
        
        saved= cv2.imwrite(
            f"dataset/User.{user_id}.{count}.jpg" ,
            face
        )
        print(f" Saved Image {count} : {saved} " )
        
        
        cv2.rectangle(frame, (x , y) , (x+w , y+h) , (255 , 0 , 0 ) , 2 )
        
    cv2.imshow("Face Registration" , frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q') :
        break
    
    if count >= 50:
        break
    
cam.release()
cv2.destroyAllWindows()

print ( " 50 face images saved successfully " )