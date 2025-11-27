import face_recognition
import cv2
import numpy as np
import math

# def face_distance_to_conf(face_distance, face_match_threshold=0.9):
#     if face_distance > face_match_threshold:
#         range = (1.0 - face_match_threshold)
#         linear_val = (1.0 - face_distance) / (range * 2.0)
#         return linear_val
#     else:
#         range = face_match_threshold
#         linear_val = 1.0 - (face_distance / (range * 2.0))
#         return linear_val + ((1.0 - linear_val) * math.pow((linear_val - 0.5) * 2, 0.2))



# Get a reference to webcam #0 (the default one)
video_capture = cv2.VideoCapture(0)

# Load a sample picture and learn how to recognize it.
# jk_image = face_recognition.load_image_file("img/jungkook.jpg")
# jk_face_encoding = face_recognition.face_encodings(jk_image)[0]

# Load a second sample picture and learn how to recognize it.
# wy_image = face_recognition.load_image_file("img/wonyoung.jpg")
# wy_face_encoding = face_recognition.face_encodings(wy_image)[0]

don_image = face_recognition.load_image_file("img/donna.jpg")
don_face_encoding = face_recognition.face_encodings(don_image)[0]


# Create arrays of known face encodings and their names
known_face_encodings = [
    don_face_encoding
]
known_face_names = [
    "Donna"
]

# Initialize some variables
face_locations = []
face_encodings = []
face_names = []
process_this_frame = True

while True:
    # Grab a single frame of video
    ret, frame = video_capture.read()

    # Only process every other frame of video to save time
    if process_this_frame:
        # Resize frame of video to 1/4 size for faster face recognition processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

        # Convert the image from BGR color (which OpenCV uses) to RGB color (which face_recognition uses)
        rgb_small_frame = small_frame[:, :, ::-1]


        # Ensure the image is in RGB format
        if len(rgb_small_frame.shape) == 2:  # Grayscale image
            rgb_small_frame = cv2.cvtColor(rgb_small_frame, cv2.COLOR_GRAY2RGB)

        # Ensure dtype is uint8
        rgb_small_frame = rgb_small_frame.astype('uint8')


        
        # Find all the faces and face encodings in the current frame of video
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        face_names = []
        face_confidences = []
        for face_encoding in face_encodings:
            # See if the face is a match for the known face(s)
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Unknown"
            # confidence = "0%"

            # Or instead, use the known face with the smallest distance to the new face
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            best_match_index = np.argmin(face_distances)

            # Calculate confidence based on the best match distance
            # confidence_value = face_distance_to_conf(face_distances[best_match_index])
            confidence_value = 1-face_distances[best_match_index]
            confidence = f"{confidence_value * 100:.2f}%"

            if matches[best_match_index]:
                name = known_face_names[best_match_index]

            face_names.append(name)
            face_confidences.append(confidence)

            print(f"{face_names} : {face_confidences}")

    process_this_frame = not process_this_frame


    # Display the results
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        # Scale back up face locations since the frame we detected in was scaled to 1/4 size
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # Draw a box around the face
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)

        # Draw a label with a name below the face
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

    # Display the resulting image
    cv2.imshow('Video', frame)

    # Hit 'q' on the keyboard to quit!
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release handle to the webcam

video_capture.release()
cv2.destroyAllWindows()



# import face_recognition
# import cv2
# import numpy as np
# import math

# def face_distance_to_conf(face_distance, face_match_threshold=0.9):
#     if face_distance > face_match_threshold:
#         range = (1.0 - face_match_threshold)
#         linear_val = (1.0 - face_distance) / (range * 2.0)
#         return linear_val
#     else:
#         range = face_match_threshold
#         linear_val = 1.0 - (face_distance / (range * 2.0))
#         return linear_val + ((1.0 - linear_val) * math.pow((linear_val - 0.5) * 2, 0.2))

# video_capture = cv2.VideoCapture(0)


# # don_images = [
# #     "img/babydonna1.jpg",
# #     "img/babydonna2.jpg",
# #     "img/babydonna3.jpg",
# #     "img/babydonna4.jpg",
# #     "img/babydonna5.jpg",
# #     "img/babydonna6.jpg",
# #     "img/babydonna7.jpg",
# #     "img/babydonna8.jpg",
# #     "img/babydonna9.jpg" 
# # ]

# don_images = [
#     "img/donna (1).jpg",
#     "img/donna (2).jpg",
#     "img/donna (3).jpg",
#     "img/donna (4).jpg",
#     "img/donna (5).jpg",
#     "img/donna (6).jpg",
#     "img/donna (7).jpg",
#     "img/donna (8).jpg",
#     "img/donna (9).jpg",
#     "img/donna (10).jpg",
#     "img/donna (11).jpg",
#     "img/donna (12).jpg",
#     "img/donna (13).jpg",
#     "img/donna.jpg"
# ]


# known_face_encodings = []
# known_face_names = []

# for img_path in don_images:
#     don_image = face_recognition.load_image_file(img_path)
#     don_face_encoding = face_recognition.face_encodings(don_image)[0]
#     known_face_encodings.append(don_face_encoding)
#     known_face_names.append("Donna")

# face_locations = []
# face_encodings = []
# face_names = []
# process_this_frame = True

# while True:
#     ret, frame = video_capture.read()

#     if process_this_frame:
#         small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

#         rgb_small_frame = small_frame[:, :, ::-1]

#         if len(rgb_small_frame.shape) == 2:  # Grayscale image
#             rgb_small_frame = cv2.cvtColor(rgb_small_frame, cv2.COLOR_GRAY2RGB)

#         rgb_small_frame = rgb_small_frame.astype('uint8')

#         face_locations = face_recognition.face_locations(rgb_small_frame)
#         face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

#         face_names = []
#         face_confidences = []

#         for face_encoding in face_encodings:
#             matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
#             name = "Unknown"

#             face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
#             best_match_index = np.argmin(face_distances)

#             confidence_value = face_distance_to_conf(face_distances[best_match_index])
#             confidence = f"{confidence_value * 100:.2f}%"

#             if matches[best_match_index]:
#                 name = known_face_names[best_match_index]

#             face_names.append(name)
#             face_confidences.append(confidence)

#             print(f"{face_names} : {face_confidences}")

#     process_this_frame = not process_this_frame

#     for (top, right, bottom, left), name, confidence in zip(face_locations, face_names, face_confidences):
#         top *= 4
#         right *= 4
#         bottom *= 4
#         left *= 4

#         cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)

#         label = f"{name} ({confidence})"

#         (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 1.0, 1)

#         text_box_top = bottom + 5 
#         cv2.rectangle(frame, (left, text_box_top), 
#                     (left + text_width, text_box_top + text_height + baseline), (0, 0, 255), cv2.FILLED)
        
#         cv2.putText(frame, label, (left, text_box_top + text_height + baseline - 5), 
#                     cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 1)


#     cv2.imshow('Video', frame)

#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# video_capture.release()
# cv2.destroyAllWindows()

