import cv2
from cv2 import aruco
from .aruco.estimate_pose_single_markers import estimate_pose_single_markers
from .aruco.enum_aruco import ArucoEnum
import numpy as np
import csv
import os

from .aruco.detect_aruco_marker import detect_aruco_marker
from ..data_processing.preprocessor import process_calibration_image

def capture_video(
   camera_matrix: np.ndarray,
   dist_coeffs: np.ndarray,
   marker_length: float = 0.035,
   video_source = 0,
   font: int = cv2.FONT_HERSHEY_SIMPLEX,
   output_file: str = 'assets/output/aruco_poses.csv',
   aruco_dict_type: int = ArucoEnum.DICT_6X6_50,
   use_preprocessing: bool = True,
   use_clahe: bool = True,
   use_sharpening: bool = True,
   preprocessing_debug: bool = False,
   show_window: bool = True,
   on_frame = None
) -> dict:
   '''
   Captures video from a specified source and detects ArUco markers in the frames.
   Args:
      camera_matrix (np.ndarray): Camera matrix for undistortion.
      dist_coeffs (np.ndarray): Distortion coefficients for undistortion.
      marker_length (float): Length of the ArUco marker's side in meters. Default is 0.035.
      video_source (int or str): Video source, can be an integer for webcam or a string for video file path. Default is 0 (webcam).
      font (int): Font type for text display. Default is cv2.FONT_HERSHEY_SIMPLEX.
      output_file (str): Path to the output CSV file for saving detected poses. Default is 'assets/output/aruco_poses.csv'.
      aruco_dict_type (int): Type of ArUco dictionary to use. Default is 8 (DICT_6X6_50).
      use_preprocessing (bool): Enable image preprocessing for improved detection. Default is True.
      use_clahe (bool): Enable CLAHE (Contrast Limited Adaptive Histogram Equalization). Default is True.
      use_sharpening (bool): Enable sharpening filter. Default is True.
      preprocessing_debug (bool): Enable debug logs for preprocessing. Default is False.
   Returns:
      dict: A dictionary containing the detected poses of ArUco markers with frame numbers as keys.
   '''
   
   os.makedirs(os.path.dirname(output_file), exist_ok=True)
   
   capture = cv2.VideoCapture(video_source)
   
   if not capture.isOpened():
      raise ValueError("Could not open video source.")
   
   poses = {}
   frame_count = 0
   
   with open(output_file, 'w', newline='') as f:
      writer = csv.DictWriter(f, fieldnames=['frame', 'marker_id', 'tvec_x', 'tvec_y', 'tvec_z', 'rvec_x', 'rvec_y', 'rvec_z'])
      writer.writeheader()
   
   while True:
      ret, img = capture.read()
      
      if not ret:
         break
      
      frame_count += 1

      img = cv2.undistort(img, camera_matrix, dist_coeffs)
      
      # Convert to grayscale for improved marker detection
      gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
      
      # Apply preprocessing for better detection in challenging conditions
      if use_preprocessing:
         gray = process_calibration_image(
            gray,
            use_grayscale=True,
            use_clahe=use_clahe,
            use_sharpening=use_sharpening,
            debug=preprocessing_debug
         )

      corners, ids, rejectedImgPoints = detect_aruco_marker(gray, aruco_dict_type=aruco_dict_type)

      if ids is not None: 
    
         rvecs, tvecs = estimate_pose_single_markers(corners, marker_length, camera_matrix, dist_coeffs)
         
         for i in range(len(ids)):
            marker_id = int(ids[i][0])
            tvec = tvecs[i].flatten()
            rvec = rvecs[i].flatten()
            
            poses[frame_count] = {
               'marker_id': marker_id,
               'tvec': tvec,
               'rvec': rvec
            }

            with open(output_file, 'a', newline='') as f:
                  writer = csv.DictWriter(f, fieldnames=['frame', 'marker_id', 'tvec_x', 'tvec_y', 'tvec_z', 'rvec_x', 'rvec_y', 'rvec_z'])
                  writer.writerow({
                     'frame': frame_count,
                     'marker_id': marker_id,
                     'tvec_x': tvec[0] * 100,
                     'tvec_y': tvec[1] * 100,
                     'tvec_z': tvec[2] * 100,
                     'rvec_x': rvec[0] * 180 / np.pi,
                     'rvec_y': rvec[1] * 180 / np.pi,
                     'rvec_z': rvec[2] * 180 / np.pi
                  })

            cv2.drawFrameAxes(img, camera_matrix, dist_coeffs, rvecs[i], tvecs[i], marker_length * 0.5, thickness=2)
            
         aruco.drawDetectedMarkers(img, corners, ids)
      
      # Convert grayscale to BGR for drawing and visualization
      gray_display = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if len(gray.shape) == 2 else gray
      
      if ids is not None:
         # Draw axes and markers on grayscale display
         for i in range(len(ids)):
            cv2.drawFrameAxes(gray_display, camera_matrix, dist_coeffs, rvecs[i], tvecs[i], marker_length * 0.5, thickness=2)
         aruco.drawDetectedMarkers(gray_display, corners, ids)
      
      if show_window:
         cv2.imshow("Aruco Marker Detection (Grayscale)", gray_display)
         if cv2.waitKey(1) & 0xFF == ord('q'):
            break

      if on_frame is not None:
         try:
            # The callback can return False to stop the video processing
            if on_frame(gray_display, frame_count) is False:
               break
         except Exception as e:
            print(f"Error in on_frame callback: {e}")

   capture.release()
   cv2.destroyAllWindows()

   return poses