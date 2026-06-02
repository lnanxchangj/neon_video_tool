import sys
import os
import cv2
import queue
import threading
import torch
import numpy as np
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QPushButton, QFileDialog, QLabel, QScrollArea, QCheckBox, 
                             QProgressBar, QSplitter, QSlider)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from processor import VideoProcessor

class ProcessThread(QThread):
    progress = pyqtSignal(int)
    finished = pyqtSignal(str)
    frame_ready = pyqtSignal(QImage)

    def __init__(self, processor, input_path, output_path):
        super().__init__()
        self.processor = processor
        self.input_path = input_path
        self.output_path = output_path
        self._is_running = True
        self.read_queue = queue.Queue(maxsize=30)
        self.write_queue = queue.Queue(maxsize=30)

    def reader_worker(self, cap):
        while self._is_running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            self.read_queue.put(frame)
        self.read_queue.put(None)

    def writer_worker(self, out):
        while self._is_running:
            frame = self.write_queue.get()
            if frame is None:
                break
            out.write(frame)
        out.release()

    def run(self):
        torch.backends.cudnn.benchmark = True
        cap = cv2.VideoCapture(self.input_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(self.output_path, fourcc, fps, (width, height))

        reader_thread = threading.Thread(target=self.reader_worker, args=(cap,))
        writer_thread = threading.Thread(target=self.writer_worker, args=(out,))
        reader_thread.start()
        writer_thread.start()

        current_frame = 0
        while self._is_running:
            frame = self.read_queue.get()
            if frame is None:
                break
            processed_frame = self.processor.process_frame(frame)
            self.write_queue.put(processed_frame)
            current_frame += 1
            if current_frame % 5 == 0 or current_frame == total_frames:
                rgb_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_frame.shape
                # Create a deep copy of the image data to prevent crash if buffer is reused
                q_img = QImage(rgb_frame.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
                self.frame_ready.emit(q_img.scaled(640, 480, Qt.AspectRatioMode.KeepAspectRatio))
                self.progress.emit(int((current_frame / total_frames) * 100))

        self.write_queue.put(None)
        reader_thread.join()
        writer_thread.join()
        cap.release()
        self.finished.emit(self.output_path)

    def stop(self):
        self._is_running = False

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI Rainbow Person Enhancer")
        self.resize(1200, 800)
        self.processor = VideoProcessor()
        self.input_path = ""
        self.first_frame = None
        self.excluded_ids = set()
        self.init_ui()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        top_layout = QHBoxLayout()
        self.btn_open = QPushButton("Open Video")
        self.btn_open.clicked.connect(self.open_video)
        top_layout.addWidget(self.btn_open)
        
        # Radius Slider
        top_layout.addWidget(QLabel("Radius:"))
        self.radius_slider = QSlider(Qt.Orientation.Horizontal)
        # Increase max to 2500 for ultra-wide transitions
        self.radius_slider.setMinimum(100); self.radius_slider.setMaximum(2500); self.radius_slider.setValue(1200)
        self.radius_slider.setFixedWidth(120)
        self.radius_slider.valueChanged.connect(self.update_radius)
        top_layout.addWidget(self.radius_slider)

        # Color Speed Slider
        top_layout.addWidget(QLabel("Speed:"))
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setMinimum(1); self.speed_slider.setMaximum(20); self.speed_slider.setValue(3)
        self.speed_slider.setFixedWidth(120)
        self.speed_slider.valueChanged.connect(self.update_color_speed)
        top_layout.addWidget(self.speed_slider)
        
        # Alpha Slider
        top_layout.addWidget(QLabel("Alpha:"))
        self.alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self.alpha_slider.setMinimum(0); self.alpha_slider.setMaximum(100); self.alpha_slider.setValue(50)
        self.alpha_slider.setFixedWidth(120)
        self.alpha_slider.valueChanged.connect(self.update_alpha)
        top_layout.addWidget(self.alpha_slider)

        # Shadow Slider
        top_layout.addWidget(QLabel("Shadow:"))
        self.shadow_slider = QSlider(Qt.Orientation.Horizontal)
        self.shadow_slider.setMinimum(0); self.shadow_slider.setMaximum(50); self.shadow_slider.setValue(5)
        self.shadow_slider.setFixedWidth(120)
        self.shadow_slider.valueChanged.connect(self.update_shadow_thickness)
        top_layout.addWidget(self.shadow_slider)

        # Preview Button
        self.btn_preview = QPushButton("Preview Effect")
        self.btn_preview.setEnabled(False)
        self.btn_preview.clicked.connect(self.preview_effect)
        top_layout.addWidget(self.btn_preview)
        
        main_layout.addLayout(top_layout)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        selection_widget = QWidget()
        selection_layout = QVBoxLayout(selection_widget)
        selection_layout.addWidget(QLabel("Exclusion List:"))
        self.scroll_area = QScrollArea()
        self.scroll_widget = QWidget()
        self.scroll_layout = QVBoxLayout(self.scroll_widget)
        self.scroll_area.setWidget(self.scroll_widget)
        self.scroll_area.setWidgetResizable(True)
        selection_layout.addWidget(self.scroll_area)
        splitter.addWidget(selection_widget)

        self.lbl_preview = QLabel("Video Preview")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setStyleSheet("background-color: black; border: 1px solid #444;")
        self.lbl_preview.setMinimumSize(640, 480)
        splitter.addWidget(self.lbl_preview)
        main_layout.addWidget(splitter)

        self.progress_bar = QProgressBar()
        main_layout.addWidget(self.progress_bar)
        
        self.btn_process = QPushButton("Start Rendering")
        self.btn_process.setEnabled(False)
        self.btn_process.setFixedHeight(40)
        self.btn_process.clicked.connect(self.start_processing)
        main_layout.addWidget(self.btn_process)

    def update_radius(self, value):
        self.processor.set_radius(value)

    def update_color_speed(self, value):
        self.processor.set_color_speed(value)

    def update_alpha(self, value):
        self.processor.set_alpha(value / 100.0)

    def update_shadow_thickness(self, value):
        self.processor.set_shadow_thickness(value)

    def preview_effect(self):
        if self.first_frame is not None:
            self.processor.set_excluded_ids(self.excluded_ids)
            processed = self.processor.process_frame(self.first_frame.copy())
            rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
            q_img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1]*3, QImage.Format.Format_RGB888).copy()
            self.lbl_preview.setPixmap(QPixmap.fromImage(q_img).scaled(640, 480, Qt.AspectRatioMode.KeepAspectRatio))

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Video", "", "Videos (*.mp4 *.avi *.mov)")
        if path:
            self.input_path = path
            self.excluded_ids = set()
            self.processor.reset()
            self.load_first_frame()

    def load_first_frame(self):
        # Safely clear the scroll layout
        while self.scroll_layout.count():
            item = self.scroll_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        
        frame, detections = self.processor.get_first_frame_detections(self.input_path)
        if frame is not None:
            self.first_frame = frame
            for det in detections:
                item = QWidget()
                lay = QHBoxLayout(item)
                crop_rgb = cv2.cvtColor(det['crop'], cv2.COLOR_BGR2RGB)
                q_img = QImage(crop_rgb.data, crop_rgb.shape[1], crop_rgb.shape[0], crop_rgb.shape[1]*3, QImage.Format.Format_RGB888).copy()
                lbl_img = QLabel()
                lbl_img.setPixmap(QPixmap.fromImage(q_img).scaled(80, 80, Qt.AspectRatioMode.KeepAspectRatio))
                cb = QCheckBox(f"ID: {det['id']}")
                cb.stateChanged.connect(lambda state, id=det['id']: self.toggle_exclusion(state, id))
                lay.addWidget(lbl_img); lay.addWidget(cb)
                self.scroll_layout.addWidget(item)
            
            self.btn_process.setEnabled(True)
            self.btn_preview.setEnabled(True)
            self.display_frame(frame)

    def toggle_exclusion(self, state, id):
        if state == 2: self.excluded_ids.add(id)
        else: self.excluded_ids.discard(id)

    def display_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        q_img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1]*3, QImage.Format.Format_RGB888).copy()
        self.lbl_preview.setPixmap(QPixmap.fromImage(q_img).scaled(640, 480, Qt.AspectRatioMode.KeepAspectRatio))

    def start_processing(self):
        out_path, _ = QFileDialog.getSaveFileName(self, "Save Result", "output_rainbow.mp4", "Video (*.mp4)")
        if out_path:
            self.processor.set_excluded_ids(self.excluded_ids)
            self.btn_process.setEnabled(False); self.btn_open.setEnabled(False)
            self.thread = ProcessThread(self.processor, self.input_path, out_path)
            self.thread.progress.connect(self.progress_bar.setValue)
            self.thread.frame_ready.connect(lambda img: self.lbl_preview.setPixmap(QPixmap.fromImage(img)))
            self.thread.finished.connect(self.on_finished)
            self.thread.start()

    def on_finished(self, path):
        self.btn_process.setEnabled(True); self.btn_open.setEnabled(True)
        print(f"Done: {path}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
