import cv2
import csv
from datetime import datetime

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")
names = {
    3: "Pranjal" ,
    50: "Vandana",
    49: "Usha"
}

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*'MJPG'))
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT , 480)

marked_ids = set()

while True:
    ret, frame =cam.read()
   
    
    if not ret:
        break
    # cv2.imshow("test", frame)
    # cv2.waitKey(1)
    
    gray=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    
    faces = face_cascade.detectMultiScale( 
        gray,
        scaleFactor= 1.1,
        minNeighbors= 8,
        minSize= (120,120)
        )
    print(len(faces))
    for ( x, y , w , h ) in faces:
        cv2.rectangle(frame,(x,y), (x+w , y+h), (0 , 255 , 0), 2)
        
        user_id , confidence = recognizer.predict(
            gray[y:y+h , x:x+w]
        )
        
        if confidence < 60:
            name = names.get(user_id , "Unknown")
        else:
            name = "Unknown"
        
       

        if name != "Unknown" and user_id not in marked_ids:
            now = datetime.now()
        
            date = now.strftime("%d-%m-%Y")
            time = now.strftime("%H:%M:%S")
            
            already_marked= False 
            try:
                with open("attendance.csv", "r") as file:
                    reader = csv.reader(file)
                    
                    for row in reader:
                        if len(row) >= 3:
                            if str (row[0]) ==str(user_id) and row[2]== date:
                                already_marked = True
                                break
                            
            except FileNotFoundError:
                pass
            
            if not already_marked:        
        
                with open("attendance.csv", "a", newline="") as file:
            
                    writer = csv.writer(file)
            
                    writer.writerow([
                        user_id,
                        name,
                        date,
                        time,
                    ])
                marked_ids.add(user_id)
                print(f"Attendance Marked: {name}")
        
            cv2.rectangle(
                frame,
                (x,y),
                (x+w , y+h),
                (255 , 0 , 0 ),
                2
            )
        
            cv2.putText(
                frame,
                name,
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0 , 255 , 0),
                2
            )
    
    cv2.imshow("Face Recognization", frame)
    
    
    if (cv2.waitKey(1) & 0xFF) ==ord('q'):
        break

cam.release()
cv2.destroyAllWindows()