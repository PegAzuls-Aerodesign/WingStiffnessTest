import cv2.aruco as aruco
import cv2

from .enum_aruco import ArucoEnum

def detect_aruco_marker(image: str, aruco_dict_type: int = ArucoEnum.DICT_6X6_50) -> tuple:
   '''
   Detects ArUco markers in an image.  
   
   Args:
      image (str): Path to the input image.
      aruco_dict_type (int): Type of ArUco dictionary to use. Default is 8 (DICT_6X6_50).
   Returns:
      tuple: The processed image, corners, and IDs of detected markers.
   '''
   
   if image is None:
      raise ValueError("Image not found.")
   
   gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
   
   aruco_dict = aruco.getPredefinedDictionary(ArucoEnum(aruco_dict_type).value)
   parameters = aruco.DetectorParameters()
   
   parameters.cornerRefinementMethod = aruco.CORNER_REFINE_CONTOUR
   
   aruco_detector = aruco.ArucoDetector(aruco_dict, parameters)

   corners, ids, rejectedImgPoints = aruco_detector.detectMarkers(gray)

   if ids is not None:
      return corners, ids, rejectedImgPoints
   
   return None, None, None