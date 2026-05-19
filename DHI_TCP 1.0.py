import socket
import time
import math
import logging
import sys
from typing import List, Tuple, Optional

try:
    import numpy as np  # type: ignore
    from PIL import Image  # type: ignore
except Exception:
    np = None  # type: ignore
    Image = None  # type: ignore


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_dhi_coordinates():
    """
    Convert the visible outline of `parrot.jpg` into scaled 3D coordinates
    for the robot, preserving proportions and staying within the boundary.

    - Start at (40, 300) pen up; draw at z_down=196.0, move at z_up=295.0.
    - Clamp all points to the boundary x∈[-125,137], y∈[215,482].
    - Smooth polyline outline sampling with explicit pen-up/down transitions.
    - Always end with pen up at z_up.
    """

    coordinates: List[Tuple[float, float, float]] = []

    # Base configuration (required start)
    start_x, start_y = 40.0, 300.0
    z_up, z_down = 295.0, 265.0

    # Drawing boundary (absolute coordinates)
    x_min, x_max = -125.0, 137.0
    y_min, y_max = 215.0, 482.0

    # Helpers
    def clamp(v: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, v))

    def move_to(x: float, y: float, z: float) -> None:
        coordinates.append((clamp(x, x_min, x_max), clamp(y, y_min, y_max), z))

    def sample_line(p0: Tuple[float, float], p1: Tuple[float, float], steps: int = 18) -> None:
        x0, y0 = p0
        x1, y1 = p1
        for i in range(1, steps + 1):
            t = i / float(steps)
            move_to(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, z_down)

    def extract_outline_from_image(img_path: str) -> Optional[List[Tuple[float, float]]]:
        """Return an ordered outline (list of points) normalized to image space [0,1]."""
        if np is None or Image is None:
            return None
        try:
            img = Image.open(img_path).convert("L")
            arr = np.array(img)
            mask = arr < 250  # treat non-white as visible
            if not mask.any():
                return None

            # Detect boundary pixels: pixel set and neighbor unset
            pad = np.pad(mask, 1, constant_values=False)
            edges = np.zeros_like(mask, dtype=bool)
            for dy, dx in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                edges |= mask & (~pad[1 + dy : 1 + dy + mask.shape[0], 1 + dx : 1 + dx + mask.shape[1]])

            ys, xs = np.where(edges)
            if len(xs) < 4:
                return None

            # Normalize to [0,1]
            minx, maxx = xs.min(), xs.max()
            miny, maxy = ys.min(), ys.max()
            w = max(maxx - minx, 1e-6)
            h = max(maxy - miny, 1e-6)
            norm_pts = np.column_stack(((xs - minx) / w, (ys - miny) / h))

            # Order points by angle around centroid for a continuous outline
            cx, cy = norm_pts.mean(axis=0)
            angles = np.arctan2(norm_pts[:, 1] - cy, norm_pts[:, 0] - cx)
            order = np.argsort(angles)
            ordered = norm_pts[order]

            # Reduce to ~200 points by uniform sampling
            target = 200
            if len(ordered) > target:
                idx = np.linspace(0, len(ordered) - 1, target).astype(int)
                ordered = ordered[idx]

            # Close the loop
            ordered_list = [(float(x), float(y)) for x, y in ordered]
            if ordered_list and ordered_list[0] != ordered_list[-1]:
                ordered_list.append(ordered_list[0])
            return ordered_list
        except Exception:
            return None

    # Extract outline; fall back to a simple rectangle if unavailable
    outline = extract_outline_from_image("parrot.jpg")
    if outline is None or len(outline) < 4:
        outline = [
            (0.05, 0.05),
            (0.95, 0.05),
            (0.95, 0.95),
            (0.05, 0.95),
            (0.05, 0.05),
        ]

    # Compute canonical bounds
    min_x_img = min(p[0] for p in outline)
    max_x_img = max(p[0] for p in outline)
    min_y_img = min(p[1] for p in outline)
    max_y_img = max(p[1] for p in outline)
    width = max_x_img - min_x_img
    height = max_y_img - min_y_img

    # Determine uniform scale and centered offset inside boundary with margin
    margin = 0.90
    box_w = x_max - x_min
    box_h = y_max - y_min
    scale = margin * min(box_w / width, box_h / height) if width > 0 and height > 0 else 1.0
    origin_x = x_min + (box_w - width * scale) / 2.0
    origin_y = y_min + (box_h - height * scale) / 2.0

    def transform(pt: Tuple[float, float]) -> Tuple[float, float]:
        return (
            origin_x + (pt[0] - min_x_img) * scale,
            origin_y + (pt[1] - min_y_img) * scale,
        )

    # Start at home
    move_to(start_x, start_y, z_up)

    # Draw outline as a single stroke
    if outline:
        start_pt = transform(outline[0])
        move_to(start_pt[0], start_pt[1], z_up)
        move_to(start_pt[0], start_pt[1], z_down)
        for a, b in zip(outline[:-1], outline[1:]):
            sample_line(transform(a), transform(b), steps=10)
        move_to(start_pt[0], start_pt[1], z_up)

    # Return home with pen up
    move_to(start_x, start_y, z_up)

    return coordinates

def send_coordinates_to_robot(coordinates, host='IP address', port=port number):
    """Send coordinates to THL 500 robot via TCP/IP with robust error handling"""
    max_retries = 3
    retry_delay = 2  # seconds
    
    for attempt in range(max_retries):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                # Set longer timeout
                s.settimeout(30)
                
                logger.info(f"Connecting to {host}:{port} (attempt {attempt+1}/{max_retries})...")
                s.connect((host, port))
                logger.info("Connection established")
                
                # initial handshake
                try:
                    
                    s.settimeout(10)
                    response = s.recv(1024).decode().strip()
                    logger.info(f"Received: {response}")
                    
                    if "ROBOT READY" not in response:
                        logger.warning(f"Unexpected response: {response}")
                        # Continue anyway
                except socket.timeout:
                    logger.warning("No initial response received, continuing anyway")
                
                
                s.settimeout(30)
                
                # Send coordinates one by one
                for idx, (x, y, z) in enumerate(coordinates):
                    # Format with more precision
                    cmd = f"{x:.3f},{y:.3f},{z:.3f}\r "
                    logger.info(f"Sending ({idx+1}/{len(coordinates)}): {cmd.strip()}")
                    
                    # Send command
                   
                    s.sendall(cmd.encode('ascii'))
                    
                    # Wait for response with error handling
                    try:
                        s.settimeout(15)
                        response = s.recv(1024).decode().strip()
                        logger.info(f"Response: {response}")
                        if response != "OK":
                            logger.warning(f"Unexpected Response : {response}")                
                    except socket.timeout:
                        logger.warning("Timeout waiting for response, continuing")
                    except Exception as e:
                        logger.error(f"Error receiving response: {e}")
                        break
                    
                    # delay between commands
                    #time.sleep(0.5)
                
                # Send end command
                logger.info("Sending end command")
                s.sendall(b"-999.000,0.000,0.000\r")
                
                # Try to receive final acknowledgment
                try:
                    response = s.recv(1024).decode().strip()
                    logger.info(f"Final response: {response}")
                except:
                    pass
                
                logger.info("Communication completed successfully")
                return True
                
        except ConnectionRefusedError:
            logger.error(f"Connection refused. Is the robot listening on port {port}?")
        except socket.timeout:
            logger.error("Connection timed out")
        except Exception as e:
            logger.error(f"Error during communication: {e}")
        
        if attempt < max_retries - 1:
            logger.info(f"Retrying in {retry_delay} seconds...")
            time.sleep(retry_delay)
    
    logger.error(f"Failed after {max_retries} attempts")
    return False

if __name__ == "__main__":
    
    dhi_coordinates = generate_dhi_coordinates()
    
    # Automatic connection with default values
    host = "IP address"
    port = port number
    
    logger.info(f"Connecting to robot at {host}:{port}")
    
    # Send the coordinates to the robot
    success = send_coordinates_to_robot(dhi_coordinates, host, port)
    
    if success:
        print("Icing operation completed successfully!")
    else:
        print("Icing operation failed. Check the logs for details.")