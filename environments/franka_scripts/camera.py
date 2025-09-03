"""
An example camera
"""
import cv2
from sensor_msgs.msg import Image,CameraInfo
from cv_bridge import CvBridge
import rospy
import numpy as np
class Camera:
    def __init__(self):
        self.info = None
        self.im = None
        self.depth = None
        rospy.Subscriber("/camera/color/image_raw", Image, self.callback)
        rospy.Subscriber("/camera/depth/image_raw", Image, self.callback3)
        rospy.Subscriber("/camera/color/camera_info",CameraInfo,self.callback2)
        print("Camera initialized")

        self.K = None


    def callback2(self,data:CameraInfo):
        if self.info is None:
            self.info = [np.asarray(data.K).reshape(3,3),np.asarray(data.D)]
            self.K = self.info[0]
    def callback(self, data):
        self.im = CvBridge().imgmsg_to_cv2(data)
        # cv2.imshow("rgb",self.im)
        # cv2.waitKey(1)
    
    def callback3(self, data):
        self.depth = CvBridge().imgmsg_to_cv2(data)

    def read(self):
        if self.im is None or self.depth is None or self.info is None:
            return False, None
        
        K = self.info[0]

        # fx = K[0, 0]
        # fy = K[1, 1]
        # cx = K[0, 2]
        # cy = K[1, 2]

        # z =  self.depth/ 1000.
            
        # H, W = z.shape
        # xi, yi = np.meshgrid(np.arange(W), np.arange(H))
        # x = (xi - cx) / fx * z
        # y = (yi - cy) / fy * z
        # pc = np.stack([x, y, z], axis=-1)
        # mask = np.logical_and(z>0.01,z<2.)
        # return self.im,pc[mask],self.im[mask,::-1]/255.
        return True, (self.im.copy(), self.depth.copy(),K)
