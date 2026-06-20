import cv2
import os
import numpy as np
from PIL import Image 

recognizer = cv2.face.LBPHFaceRecognizer_create()

dataset_path = "dataset"

face_samples = []
ids = []

for image_name in os.listdir(dataset_path):
    
    image_path= os.path.join( dataset_path, image_name )
    pil_image= Image.open(image_path).convert('L')
    image_np=np.array(pil_image , 'uint8')
    user_id= int(image_name.split(".")[1])
    
    face_samples.append(image_np)
    ids.append(user_id)
    
recognizer.train(face_samples, np.array(ids))
recognizer.save("trainer.yml") 

print(" Model Training Complete ! ")
print("trainer.yml file created successfully")   