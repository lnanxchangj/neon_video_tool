import cv2
import os
import numpy as np
from ultralytics import YOLO
import torch
import torchvision.transforms.functional as TF

class VideoProcessor:
    def __init__(self, model_path=None):
        if model_path is None:
            # Default to the model file in the same directory as this script
            base_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(base_dir, 'yolo11x-seg.pt')
            
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        # YOLO11x is the most powerful model
        self.model = YOLO(model_path).to(self.device)
        
        if self.device == 'cuda':
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self.model.predict(dummy, verbose=False, half=True)
            
        self.excluded_ids = set()
        self.alpha = 0.5 # Default transparency
        self.frame_count = 0
        self.color_speed = 3 # Default speed
        self.radius = 1200.0 # Significantly larger default radius
        self.shadow_thickness = 5 # Default shadow thickness

    def set_excluded_ids(self, ids):
        self.excluded_ids = set(ids)

    def set_alpha(self, alpha):
        """Sets the transparency of the silhouette effect (0.0 to 1.0)."""
        self.alpha = alpha

    def set_color_speed(self, speed):
        """Sets the frequency of color transformation (higher = faster)."""
        self.color_speed = speed

    def set_radius(self, radius):
        """Sets the expansion radius of the radial gradient (Higher = fewer bands)."""
        self.radius = float(radius)

    def set_shadow_thickness(self, thickness):
        """Sets the thickness of the edge shadow."""
        self.shadow_thickness = int(thickness)

    def reset(self):
        """Resets processor state for a new video."""
        self.frame_count = 0
        self.excluded_ids = set()
        # Reset YOLO tracker state if possible (simply re-instantiating or calling track with persist=False once can help)
        # For now, just clearing our own state.

    def apply_global_shadow_gpu(self, frame_tensor, masks, active_indices):
        """Applies shadow effect once for all people to optimize performance."""
        if self.shadow_thickness <= 0 or len(active_indices) == 0:
            return frame_tensor
            
        h, w = frame_tensor.shape[1:]
        # Use 0.5x resolution for shadow calculation to significantly boost speed.
        # Shadows are blurry by nature, so lower resolution is visually acceptable.
        scale = 0.5
        sh, sw = int(h * scale), int(w * scale)
        
        # Combine all active masks into one union mask
        active_masks = masks[active_indices]
        combined_mask, _ = torch.max(active_masks, dim=0)
        combined_mask = combined_mask.unsqueeze(0).unsqueeze(0) # [1, 1, H, W]
        
        # 1. Downsample for speed
        low_res_mask = torch.nn.functional.interpolate(combined_mask, size=(sh, sw), mode='nearest')
        
        # 2. Dilate at lower resolution
        scaled_thickness = max(1, int(self.shadow_thickness * scale))
        kernel_size = 2 * scaled_thickness + 1
        dilated = torch.nn.functional.max_pool2d(
            low_res_mask, 
            kernel_size=kernel_size, 
            stride=1, 
            padding=scaled_thickness
        )
        
        # 3. Blur at lower resolution
        blurred = TF.gaussian_blur(dilated, kernel_size=[11, 11], sigma=[4.0, 4.0])
        
        # 4. Upsample and Apply to frame
        shadow_mask = torch.nn.functional.interpolate(blurred, size=(h, w), mode='bilinear', align_corners=True)
        s_mask = shadow_mask.squeeze(0) # [1, H, W]
        
        # Opacity follows self.alpha
        return frame_tensor * (1 - s_mask * self.alpha)

    def get_rainbow_color_tensor(self, offset=0):
        hue = (self.frame_count + offset) % 180
        hsv = np.uint8([[[hue, 255, 255]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
        return torch.tensor([bgr[0], bgr[1], bgr[2]], device=self.device, dtype=torch.float32).view(3, 1, 1)

    def apply_neon_rainbow_gpu(self, frame_tensor, mask_tensor, obj_id):
        """Dynamic radial gradient rainbow effect with robust color mapping."""
        mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0) # [1, 1, H, W]
        
        # 1. Smoothing & Anti-aliasing
        smooth_mask = TF.gaussian_blur(mask_tensor, kernel_size=[11, 11], sigma=[4.0, 4.0])
        alpha_mask = torch.clamp((smooth_mask - 0.4) * 5, 0, 1) 
        mask_2d = alpha_mask.squeeze() # [H, W]
        mask_3d = mask_2d.unsqueeze(0) # [1, H, W]

        # 2. Create Radial Gradient
        coords = torch.nonzero(mask_2d > 0.5)
        if coords.shape[0] > 0:
            center_y, center_x = coords.float().mean(dim=0)
            h, w = mask_2d.shape
            # Efficiently create grid on GPU
            y_grid = torch.arange(h, device=self.device).view(h, 1)
            x_grid = torch.arange(w, device=self.device).view(1, w)
            
            dist = torch.sqrt((y_grid - center_y)**2 + (x_grid - center_x)**2)
            dist_norm = (dist / self.radius) 
        else:
            dist_norm = torch.zeros_like(mask_2d)

        # 3. Dynamic Rainbow Mapping
        # Use a smaller multiplier (40 instead of 60) to make the gradient even broader
        hue_base = float(self.frame_count + (obj_id if obj_id is not None else 0) * 40)
        hue_map = (hue_base + dist_norm * 40) % 180.0
        
        h_norm = hue_map / 180.0
        
        # Robust spectral color mapping
        r = torch.abs(h_norm * 6.0 - 3.0) - 1.0
        g = 2.0 - torch.abs(h_norm * 6.0 - 2.0)
        b = 2.0 - torch.abs(h_norm * 6.0 - 4.0)
        
        rainbow_tensor = torch.stack([b, g, r], dim=0).clamp(0, 1) * 255.0
        colored_silhouette = rainbow_tensor * mask_2d
        
        # 4. Seamless Blending with Alpha support
        fill_layer = (frame_tensor * (1 - self.alpha)) + (colored_silhouette * self.alpha)
        combined = (frame_tensor * (1 - mask_3d)) + (fill_layer * mask_3d)
        
        return torch.clamp(combined, 0, 255)

    def process_frame(self, frame, track=True):
        self.frame_count += self.color_speed
        
        # Use imgsz=896 (multiple of 32) to be safer for VRAM on 8GB cards
        results = self.model.track(
            frame, 
            persist=True, 
            classes=[0], 
            verbose=False, 
            conf=0.35, 
            iou=0.7,
            half=(self.device == 'cuda'),
            retina_masks=True,
            imgsz=896 
        )

        if not results or results[0].masks is None:
            return frame

        res = results[0]
        # Masks are now at full resolution [N, H, W]
        masks = res.masks.data 
        ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else range(len(masks))
        
        h, w = frame.shape[:2]
        frame_tensor = torch.from_numpy(frame).to(self.device, dtype=torch.float32).permute(2, 0, 1)
        
        # Filter active masks for global processing
        active_indices = [i for i, obj_id in enumerate(ids) if obj_id not in self.excluded_ids]
        
        # 1. Apply global shadow once (Major Performance Optimization)
        frame_tensor = self.apply_global_shadow_gpu(frame_tensor, masks, active_indices)
        
        # 2. Apply individual rainbow effects
        for i in active_indices:
            obj_id = ids[i]
            mask = masks[i]
            # If for some reason retina_masks didn't match frame size, resize it properly
            if mask.shape != (h, w):
                mask = mask.unsqueeze(0).unsqueeze(0)
                mask = torch.nn.functional.interpolate(mask, size=(h, w), mode='bilinear', align_corners=True).squeeze()
            
            frame_tensor = self.apply_neon_rainbow_gpu(frame_tensor, mask, obj_id)
            
        return frame_tensor.permute(1, 2, 0).byte().cpu().numpy()

    def get_first_frame_detections(self, video_path):
        cap = cv2.VideoCapture(video_path)
        success, frame = cap.read()
        cap.release()
        
        if not success:
            return None, []

        results = self.model.track(frame, persist=True, classes=[0], verbose=False)
        detections = []
        
        if results and results[0].masks is not None:
            res = results[0]
            masks = res.masks.data.cpu().numpy()
            boxes = res.boxes.xyxy.cpu().numpy().astype(int)
            ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else range(len(masks))
            
            h, w = frame.shape[:2]
            for i in range(len(masks)):
                x1, y1, x2, y2 = boxes[i]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                crop = frame[y1:y2, x1:x2].copy()
                detections.append({
                    'id': ids[i],
                    'box': (x1, y1, x2, y2),
                    'crop': crop
                })
                
        return frame, detections
