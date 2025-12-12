import numpy as np
import cv2
import time
from collections import deque

class OpticalFlowTracker:
    """Optical flow tracking with statistics and advanced visualization"""
    
    def __init__(self, video_path, max_corners=100, quality_level=0.3, 
                 min_distance=7, block_size=7, win_size=15, max_level=2):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Video properties
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Parameters for corner detection
        self.feature_params = dict(
            maxCorners=max_corners,
            qualityLevel=quality_level,
            minDistance=min_distance,
            blockSize=block_size
        )
        
        # Parameters for Lucas-Kanade optical flow
        self.lk_params = dict(
            winSize=(win_size, win_size),
            maxLevel=max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        # Colors for visualization
        self.colors = np.random.randint(0, 255, (max_corners, 3))
        
        # Statistics tracking
        self.stats = {
            'points_per_frame': [],
            'velocities': [],
            'frame_times': deque(maxlen=30)
        }
        
        self.frame_number = 0
        self.paused = False
        
    def get_video_info(self):
        """Display video information"""
        print("=" * 50)
        print("VIDEO INFORMATION")
        print("=" * 50)
        print(f"Resolution: {self.width}x{self.height}")
        print(f"FPS: {self.fps}")
        print(f"Total frames: {self.total_frames}")
        print(f"Duration: {self.total_frames/self.fps:.2f} seconds")
        print("=" * 50)
        
    def calculate_velocity(self, old_points, new_points):
        """Calculate average velocity of tracked points"""
        if len(old_points) == 0:
            return 0
        distances = np.sqrt(np.sum((new_points - old_points)**2, axis=1))
        return np.mean(distances)
    
    def create_side_panel(self):
        """Create a side panel with circular gauges and mini-graphs"""
        panel_width = 350
        panel_height = self.height
        panel = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
        panel[:] = (25, 25, 35)
        
        # Title with gradient background
        title_height = 60
        for i in range(title_height):
            color_val = int(50 + (i / title_height) * 30)
            cv2.line(panel, (0, i), (panel_width, i), (color_val, color_val, color_val + 10), 1)
        
        cv2.putText(panel, 'FLOW METRICS', (60, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Frame progress bar
        y_offset = 80
        progress = self.frame_number / self.total_frames if self.total_frames > 0 else 0
        bar_width = 300
        bar_height = 20
        bar_x = 25
        
        # Background bar
        cv2.rectangle(panel, (bar_x, y_offset), (bar_x + bar_width, y_offset + bar_height),
                     (50, 50, 60), -1)
        # Progress bar
        filled_width = int(bar_width * progress)
        cv2.rectangle(panel, (bar_x, y_offset), (bar_x + filled_width, y_offset + bar_height),
                     (0, 200, 255), -1)
        # Border
        cv2.rectangle(panel, (bar_x, y_offset), (bar_x + bar_width, y_offset + bar_height),
                     (100, 100, 120), 2)
        
        cv2.putText(panel, f'Frame {self.frame_number}/{self.total_frames}',
                   (bar_x, y_offset - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Circular gauge for points tracked
        y_offset = 140
        if self.stats['points_per_frame']:
            current_points = self.stats['points_per_frame'][-1]
            max_points = self.feature_params['maxCorners']
            
            center = (100, y_offset + 60)
            radius = 50
            
            # Draw outer circle
            cv2.circle(panel, center, radius + 5, (60, 60, 70), -1)
            cv2.circle(panel, center, radius, (40, 40, 50), -1)
            
            # Draw arc for points
            angle = int(360 * (current_points / max_points))
            for i in range(angle):
                rad = np.radians(i - 90)
                x1 = int(center[0] + (radius - 8) * np.cos(rad))
                y1 = int(center[1] + (radius - 8) * np.sin(rad))
                x2 = int(center[0] + radius * np.cos(rad))
                y2 = int(center[1] + radius * np.sin(rad))
                
                # Color gradient from green to yellow
                color_r = int(255 * (i / 360))
                color_g = 255
                cv2.line(panel, (x1, y1), (x2, y2), (0, color_g, color_r), 3)
            
            # Center text
            cv2.putText(panel, str(current_points), (center[0] - 20, center[1] + 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
            
            cv2.putText(panel, 'POINTS', (center[0] - 35, y_offset + 130),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Speedometer for velocity
        if self.stats['velocities']:
            avg_velocity = np.mean(list(self.stats['velocities'])[-30:])
            max_velocity = 20  # Maximum expected velocity
            
            center = (250, y_offset + 60)
            radius = 50
            
            # Draw outer circle
            cv2.circle(panel, center, radius + 5, (60, 60, 70), -1)
            cv2.circle(panel, center, radius, (40, 40, 50), -1)
            
            # Draw speed arc
            angle = int(180 * min(avg_velocity / max_velocity, 1.0))
            for i in range(angle):
                rad = np.radians(180 + i)
                x1 = int(center[0] + (radius - 8) * np.cos(rad))
                y1 = int(center[1] + (radius - 8) * np.sin(rad))
                x2 = int(center[0] + radius * np.cos(rad))
                y2 = int(center[1] + radius * np.sin(rad))
                
                # Color from green to red
                if i < 60:
                    color = (0, 255, 0)
                elif i < 120:
                    color = (0, 255, 255)
                else:
                    color = (0, 165, 255)
                
                cv2.line(panel, (x1, y1), (x2, y2), color, 3)
            
            # Needle
            needle_angle = np.radians(180 + angle)
            needle_x = int(center[0] + (radius - 10) * np.cos(needle_angle))
            needle_y = int(center[1] + (radius - 10) * np.sin(needle_angle))
            cv2.line(panel, center, (needle_x, needle_y), (255, 255, 255), 3)
            cv2.circle(panel, center, 5, (255, 255, 255), -1)
            
            # Value text
            cv2.putText(panel, f'{avg_velocity:.1f}', (center[0] - 25, center[1] + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.putText(panel, 'VELOCITY', (center[0] - 40, y_offset + 130),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Mini line graph for velocity history
        y_offset = 300
        graph_height = 100
        graph_width = 300
        graph_x = 25
        
        cv2.putText(panel, 'Velocity History', (graph_x, y_offset - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Graph background
        cv2.rectangle(panel, (graph_x, y_offset), 
                     (graph_x + graph_width, y_offset + graph_height),
                     (35, 35, 45), -1)
        
        if len(self.stats['velocities']) > 1:
            velocities = list(self.stats['velocities'])[-60:]  # Last 60 frames
            max_vel = max(velocities) if max(velocities) > 0 else 1
            
            points = []
            for i, vel in enumerate(velocities):
                x = graph_x + int((i / len(velocities)) * graph_width)
                y = y_offset + graph_height - int((vel / max_vel) * graph_height)
                points.append((x, y))
            
            # Draw filled area
            if len(points) > 0:
                filled_points = points + [(points[-1][0], y_offset + graph_height),
                                         (points[0][0], y_offset + graph_height)]
                pts = np.array(filled_points, np.int32)
                cv2.fillPoly(panel, [pts], (0, 100, 150))
            
            # Draw line
            for i in range(len(points) - 1):
                cv2.line(panel, points[i], points[i + 1], (0, 200, 255), 2)
        
        # Grid lines
        for i in range(5):
            y = y_offset + int((i / 4) * graph_height)
            cv2.line(panel, (graph_x, y), (graph_x + graph_width, y),
                    (50, 50, 60), 1, cv2.LINE_AA)
        
        # FPS indicator with animated bars
        y_offset = 430
        if self.stats['frame_times']:
            fps_actual = 1.0 / np.mean(self.stats['frame_times'])
            
            cv2.putText(panel, 'Processing FPS', (25, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            
            # Draw bar chart style FPS
            bar_height_px = int((fps_actual / 60) * 80)  # Assuming max 60 FPS
            bar_x = 25
            bar_y = y_offset + 20
            bar_width_px = 100
            
            # Background
            cv2.rectangle(panel, (bar_x, bar_y), (bar_x + bar_width_px, bar_y + 80),
                         (35, 35, 45), -1)
            
            # Animated bars
            num_bars = 10
            bar_spacing = bar_width_px // num_bars
            for i in range(num_bars):
                if i < int((fps_actual / 60) * num_bars):
                    bar_h = bar_height_px - (i * 5)
                    color = (0, 255 - i * 20, 100 + i * 15)
                    x = bar_x + i * bar_spacing + 2
                    cv2.rectangle(panel, (x, bar_y + 80 - bar_h),
                                (x + bar_spacing - 4, bar_y + 80), color, -1)
            
            cv2.putText(panel, f'{fps_actual:.1f}', (bar_x + bar_width_px + 10, bar_y + 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        
        # Controls section at bottom
        y_offset = panel_height - 80
        cv2.rectangle(panel, (0, y_offset), (panel_width, panel_height), (35, 35, 45), -1)
        
        cv2.putText(panel, 'CONTROLS', (120, y_offset + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
        
        controls = [
            'ESC : Quit',
            'R : Reset Points',
            'SPACE : Pause/Resume'
        ]
        
        y = y_offset + 45
        for control in controls:
            cv2.putText(panel, control, (30, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
            y += 15
        
        return panel
    
    def combine_video_and_panel(self, video_frame, panel):
        """Combine video and side panel"""
        combined_width = video_frame.shape[1] + panel.shape[1]
        combined_height = max(video_frame.shape[0], panel.shape[0])
        
        combined = np.zeros((combined_height, combined_width, 3), dtype=np.uint8)
        combined[:video_frame.shape[0], :video_frame.shape[1]] = video_frame
        combined[:panel.shape[0], video_frame.shape[1]:] = panel
        
        return combined
    
    def run(self):
        """Main tracking loop"""
        self.get_video_info()
        
        # Read first frame
        ret, old_frame = self.cap.read()
        if not ret:
            print("Error: Cannot read first frame")
            return
        
        old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
        p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, **self.feature_params)
        
        if p0 is None:
            print("Error: No features detected in first frame")
            return
        
        print(f"\nInitial points detected: {len(p0)}")
        print("Starting tracking...\n")
        
        # Create mask for drawing
        mask = np.zeros_like(old_frame)
        
        # Store current frame for pause functionality
        current_img = old_frame.copy()
        
        while True:
            start_time = time.time()
            
            if not self.paused:
                ret, frame = self.cap.read()
                
                if not ret:
                    print("\nEnd of video reached")
                    break
                
                self.frame_number += 1
                frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # Calculate optical flow
                p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **self.lk_params)
                
                if p1 is not None and st is not None:
                    # Select good points
                    good_new = p1[st == 1]
                    good_old = p0[st == 1]
                    
                    # Calculate statistics
                    self.stats['points_per_frame'].append(len(good_new))
                    if len(good_new) > 0:
                        velocity = self.calculate_velocity(good_old, good_new)
                        self.stats['velocities'].append(velocity)
                    
                    # Draw tracks
                    for i, (new, old) in enumerate(zip(good_new, good_old)):
                        a, b = int(new[0]), int(new[1])
                        c, d = int(old[0]), int(old[1])
                        
                        # Draw trajectory line
                        mask = cv2.line(mask, (a, b), (c, d), 
                                      self.colors[i % len(self.colors)].tolist(), 2)
                        # Draw current point
                        frame = cv2.circle(frame, (a, b), 5, 
                                         self.colors[i % len(self.colors)].tolist(), -1)
                    
                    # Combine frame and mask
                    img = cv2.add(frame, mask)
                    
                    # Create side panel with gauges and graphs
                    panel = self.create_side_panel()
                    
                    # Combine video and panel
                    img = self.combine_video_and_panel(img, panel)
                    
                    # Update for next iteration
                    old_gray = frame_gray.copy()
                    p0 = good_new.reshape(-1, 1, 2)
                    
                    # Re-detect if too few points
                    if len(good_new) < 10:
                        print(f"Frame {self.frame_number}: Low point count ({len(good_new)}), re-detecting...")
                        p0 = cv2.goodFeaturesToTrack(frame_gray, mask=None, **self.feature_params)
                        if p0 is not None:
                            mask = np.zeros_like(frame)
                            print(f"New points detected: {len(p0)}")
                else:
                    print(f"Frame {self.frame_number}: Optical flow lost, re-initializing...")
                    p0 = cv2.goodFeaturesToTrack(frame_gray, mask=None, **self.feature_params)
                    if p0 is not None:
                        mask = np.zeros_like(frame)
                        old_gray = frame_gray.copy()
                        img = frame
                        
                        # Still create panel even when flow is lost
                        panel = self.create_side_panel()
                        img = self.combine_video_and_panel(img, panel)
                    else:
                        continue
                
                current_img = img.copy()
                
                # Record frame time
                self.stats['frame_times'].append(time.time() - start_time)
            else:
                # When paused, just redraw the same frame
                img = current_img.copy()
            
            # Display
            cv2.imshow('Optical Flow Tracker - Version 1', img)
            
            # Handle keyboard input
            key = cv2.waitKey(30) & 0xFF
            if key == 27:  # ESC
                print("\nStopped by user")
                break
            elif key == ord('r'):  # Reset
                print("\nResetting points...")
                if not self.paused:
                    p0 = cv2.goodFeaturesToTrack(frame_gray, mask=None, **self.feature_params)
                    mask = np.zeros_like(frame)
                    if p0 is not None:
                        print(f"New points detected: {len(p0)}")
            elif key == ord(' '):  # Pause/Resume
                self.paused = not self.paused
                print(f"\n{'Paused' if self.paused else 'Resumed'}")
        
        self.cleanup()
    
    def cleanup(self):
        """Release resources and show final statistics"""
        cv2.destroyAllWindows()
        self.cap.release()
        
        print("\n" + "=" * 50)
        print("FINAL STATISTICS")
        print("=" * 50)
        if self.stats['points_per_frame']:
            print(f"Average points tracked: {np.mean(self.stats['points_per_frame']):.2f}")
            print(f"Min points tracked: {np.min(self.stats['points_per_frame'])}")
            print(f"Max points tracked: {np.max(self.stats['points_per_frame'])}")
        if self.stats['velocities']:
            print(f"Average velocity: {np.mean(self.stats['velocities']):.2f} px/frame")
            print(f"Max velocity: {np.max(self.stats['velocities']):.2f} px/frame")
        print("=" * 50)


# Usage
if __name__ == "__main__":
    tracker = OpticalFlowTracker(
        video_path='beysSmaller.mp4',
        max_corners=100,
        quality_level=0.3,
        min_distance=7,
        block_size=7,
        win_size=15,
        max_level=2
    )
    tracker.run()