import cv2.aruco as aruco
import cv2

def detect_aruco_marker(image: str, aruco_dict_type: int = aruco.DICT_6X6_50) -> tuple:
   '''
   Detects ArUco markers in an image.  
   
   Args:
      image (str): Path to the input image.
      aruco_dict_type (str): Type of ArUco dictionary to use. Default is "DICT_6X6_250".
   Returns:
      tuple: The processed image, corners, and IDs of detected markers.
   '''
   
   if image is None:
      raise ValueError("Image not found.")
   
   gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
   
   aruco_dict = aruco.getPredefinedDictionary(aruco_dict_type)
   parameters = aruco.DetectorParameters()
   
   aruco_detector = aruco.ArucoDetector(aruco_dict, parameters)
   
   corners, ids, rejectedImgPoints = aruco_detector.detectMarkers(gray)
   
   if ids is not None:
      aruco.drawDetectedMarkers(image, corners, ids)
      return corners, ids, rejectedImgPoints
   else:
      print("No markers detected.")
      return None, None, None