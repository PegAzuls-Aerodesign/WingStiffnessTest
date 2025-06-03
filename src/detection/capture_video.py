import cv2
from cv2 import aruco
import numpy as np
import csv

from .aruco.detect_aruco_marker import detect_aruco_marker

def capture_video(camera_matrix: np.ndarray, dist_coeffs: np.ndarray, marker_length: float =0.035, video_source = 0, font: int = cv2.FONT_HERSHEY_SIMPLEX) -> dict:
   '''
   Captures video from a specified source and detects ArUco markers in the frames.
   Args:
      camera_matrix (np.ndarray): Camera matrix for undistortion.
      dist_coeffs (np.ndarray): Distortion coefficients for undistortion.
      marker_length (float): Length of the ArUco marker's side in meters. Default is 0.035.
      video_source (int or str): Video source, can be an integer for webcam or a string for video file path. Default is 0 (webcam).
      font (int): Font type for text display. Default is cv2.FONT_HERSHEY_SIMPLEX.
   Returns:
      dict: A dictionary containing the detected poses of ArUco markers with frame numbers as keys.
   '''
   
   capture = cv2.VideoCapture(video_source)
   
   if not capture.isOpened():
      raise ValueError("Could not open video source.")
   
   poses = {}
   total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
   frame_count = 0
   
   while True:
      ret, img = capture.read()
      
      if not ret:
         print("Failed to capture frame. Exiting...")
         break
      frame_count += 1

      # TO-DO: implement undistortion image here

      corners, ids, rejectedImgPoints = detect_aruco_marker(img)

      if ids is not None:         
         rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(corners, marker_length, camera_matrix, dist_coeffs)
         
         for i in range(len(ids)):
            current_frame = frame_count
            current_marker_id = int(ids[i][0])
            current_tvec = tvecs[i].flatten()
            current_rvec = rvecs[i].flatten()
            
            poses[current_frame] = {
               'marker_id': current_marker_id,
               'translation_vector': current_tvec,
               'rotation_vector': current_rvec
            }
            
            with open('assets\\output\\aruco_poses.csv', 'a', newline='') as f:
               writer = csv.DictWriter(f, fieldnames=['frame', 'marker_id', 'tvec_x', 'tvec_y', 'tvec_z', 'rvec_x', 'rvec_y', 'rvec_z'])
               if f.tell() == 0:
                  writer.writeheader()
               writer.writerow({
                  'frame': current_frame,
                  'marker_id': current_marker_id,
                  'tvec_x': current_tvec[0],
                  'tvec_y': current_tvec[1],
                  'tvec_z': current_tvec[2],
                  'rvec_x': current_rvec[0],
                  'rvec_y': current_rvec[1],
                  'rvec_z': current_rvec[2]
               })

            cv2.drawFrameAxes(img, camera_matrix, dist_coeffs, rvecs[i], tvecs[i], marker_length * 0.5, thickness=2)
            
            # TO-DO: display the variation
            
         aruco.drawDetectedMarkers(img, corners, ids)
      
      cv2.imshow("Aruco Marker Detection", img)

      if cv2.waitKey(1) & 0xFF == ord('q'):
         break

   capture.release()
   cv2.destroyAllWindows()

   return poses