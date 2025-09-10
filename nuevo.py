#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
import time

class CameraCalibrator(Node):
    def _init_(self):
        super()._init_('camera_calibrator')
        self.bridge = CvBridge()

        # parámetros de calibración
        self.pattern_size = (7, 4)
        self.square_size = 30.0
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

        self.objp = np.zeros((self.pattern_size[0]*self.pattern_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:self.pattern_size[0], 0:self.pattern_size[1]].T.reshape(-1, 2)
        self.objp *= self.square_size

        self.objpoints = []
        self.imgpoints = []

        self.max_captures = 15
        self.captured = 0
        self.last_capture_time = time.time()

        # suscribirse al topic de imagen
        self.subscription = self.create_subscription(
            Image,
            '/image_raw',  # ajusta este topic a tu fuente
            self.image_callback,
            10
        )

        cv2.namedWindow("Calibración", cv2.WINDOW_NORMAL)
        self.get_logger().info("Nodo de calibración iniciado. Busca patrón 7x4...")

    def image_callback(self, msg):
        if self.captured >= self.max_captures:
            return  # ya tenemos suficientes capturas

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"Error al convertir imagen: {e}")
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, self.pattern_size, None)

        if found:
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), self.criteria)
            cv2.drawChessboardCorners(frame, self.pattern_size, corners2, found)

            if time.time() - self.last_capture_time > 1.5:
                self.objpoints.append(self.objp.copy())
                self.imgpoints.append(corners2)
                self.captured += 1
                self.last_capture_time = time.time()
                self.get_logger().info(f"📷 Captura guardada ({self.captured}/{self.max_captures})")

        cv2.imshow("Calibración", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            rclpy.shutdown()

        # si ya se completó la captura, calibrar
        if self.captured >= self.max_captures:
            self.calibrate_camera(gray.shape[::-1])
            rclpy.shutdown()

    def calibrate_camera(self, image_size):
        if len(self.objpoints) < 10:
            self.get_logger().warn("No hay suficientes capturas para calibrar.")
            return

        self.get_logger().info("🔧 Calibrando cámara...")

        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            self.objpoints, self.imgpoints, image_size, None, None
        )

        print("\n✅ Calibración completa")
        print("Matriz intrínseca:\n", mtx)
        print("Coeficientes de distorsión:\n", dist)

def main(args=None):
    rclpy.init(args=args)
    node = CameraCalibrator()
    rclpy.spin(node)
    node.destroy_node()
    cv2.destroyAllWindows()
    rclpy.shutdown()

if __name__ == '__main__':
    main()