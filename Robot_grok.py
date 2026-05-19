import streamlit as st
import requests
import socket
import time
import json
import logging
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


st.set_page_config(
    page_title="Toshiba THL-500 Robot Controller",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if 'coordinates' not in st.session_state:
    st.session_state.coordinates = []
if 'history' not in st.session_state:
    st.session_state.history = []


X_MIN = -125
X_MAX = 137
Y_TOP_LEFT = 482
Y_TOP_RIGHT = 478
Y_BOTTOM_LEFT = 215
Y_BOTTOM_RIGHT = 227
Z_PEN_DOWN = 219  # pen-down position (change according to your robot's specs)
Z_PEN_UP = 295    #  pen-up position

def get_y_limits_for_x(x):
    """Calculate valid Y range for a given X coordinate (trapezoidal workspace)"""
    t = (x - X_MIN) / (X_MAX - X_MIN)
    y_top = Y_TOP_LEFT + t * (Y_TOP_RIGHT - Y_TOP_LEFT)
    y_bottom = Y_BOTTOM_LEFT + t * (Y_BOTTOM_RIGHT - Y_BOTTOM_LEFT)
    return y_bottom, y_top

def validate_coordinates(coords):
    """Validate and clamp coordinates to trapezoidal workspace"""
    validated = []
    for coord in coords:
        x, y, z = float(coord[0]), float(coord[1]), float(coord[2])
        
        
        x = max(X_MIN, min(X_MAX, x))
        
        
        y_min, y_max = get_y_limits_for_x(x)
        y = max(y_min, min(y_max, y))
        
        
        z = Z_PEN_DOWN if z < (Z_PEN_DOWN + Z_PEN_UP) / 2 else Z_PEN_UP
        
        validated.append([x, y, z])
    
    return validated


SYSTEM_PROMPT = f"""You are a robotic arm coordinate generator for a Toshiba THL-500 robot.

CRITICAL RULES:
1. Output ONLY a JSON array of coordinates: [[x1, y1, z1], [x2, y2, z2], ...]
2. Workspace boundaries (in mm):
   - X range: {X_MIN} to {X_MAX}
   - Y range: {Y_BOTTOM_LEFT} to {Y_TOP_LEFT} (approximately)
   - Safe center position: X=6, Y=348
3. Z-axis rules (CRITICAL):
   - Z={Z_PEN_DOWN} for pen DOWN (drawing)
   - Z={Z_PEN_UP} for pen UP (moving without drawing)
   - ALWAYS start with Z={Z_PEN_UP}
   - ALWAYS end with Z={Z_PEN_UP}
   - Lift pen to Z={Z_PEN_UP} between strokes
4. For WRITING TEXT/LETTERS:
   - Use simple single-stroke stick letters (like using a pencil without lifting)
   - Letter height: 60mm
   - Letter width: ~40mm
   - Space between letters: 20mm
   - Start position for first letter: X=-30, Y=318
   - Write letters from left to right
   - For each letter:
     * Move to starting position with pen up (Z={Z_PEN_UP})
     * Lower pen (Z={Z_PEN_DOWN})
     * Draw letter strokes
     * Lift pen (Z={Z_PEN_UP})
     * Move to next letter position
5. For SHAPES (circle, square, star, heart):
   - Use smooth curves with 20-40 points
   - Center at X=6, Y=348
   - Size: ~80mm
6. Return ONLY valid JSON array, no explanations, no markdown code blocks

EXAMPLE - Letter "L":
[[-30, 318, {Z_PEN_UP}], [-30, 318, {Z_PEN_DOWN}], [-30, 378, {Z_PEN_DOWN}], [-30, 318, {Z_PEN_DOWN}], [10, 318, {Z_PEN_DOWN}], [10, 318, {Z_PEN_UP}]]

Now generate coordinates for the user's request."""

def generate_coordinates_with_groq(prompt, api_key):
    """Generate coordinates using Groq AI"""
    try:
        full_prompt = f"{SYSTEM_PROMPT}\n\nUser request: {prompt}"
        
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {api_key}'
        }
        data = {
            "model": "llama-3.3-70b-versatile",
            "messages": [{"role": "user", "content": full_prompt}],
            "temperature": 0.5
        }
        
        with st.spinner("🤖 Groq AI is generating coordinates..."):
            response = requests.post(url, headers=headers, json=data, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                response_text = result['choices'][0]['message']['content'].strip()
                
                # Clean up response
                if response_text.startswith("```"):
                    response_text = response_text.split("```")[1]
                    if response_text.startswith("json"):
                        response_text = response_text[4:]
                    response_text = response_text.strip()
                
                # Parse JSON
                coordinates = json.loads(response_text)
                validated = validate_coordinates(coordinates)
                return validated
            else:
                error_data = response.json()
                error_msg = error_data.get('error', {}).get('message', 'Unknown error')
                st.error(f"Groq API Error: {error_msg}")
                return None
            
    except json.JSONDecodeError as e:
        st.error(f"Failed to parse AI response as JSON: {e}")
        with st.expander("See AI response"):
            st.code(response_text)
        return None
    except Exception as e:
        st.error(f"Error: {e}")
        return None

def generate_fallback_pattern(request):
    """Generate fallback patterns when AI fails"""
    import math
    request = request.lower()
    
    center_x = 6
    center_y = 348
    
    coordinates = [[center_x, center_y, Z_PEN_UP]]
    
    if 'circle' in request:
        radius = 40
        coordinates.append([center_x + radius, center_y, Z_PEN_UP])
        coordinates.append([center_x + radius, center_y, Z_PEN_DOWN])
        for i in range(1, 37):
            angle = 2 * math.pi * i / 36
            x = center_x + radius * math.cos(angle)
            y = center_y + radius * math.sin(angle)
            coordinates.append([x, y, Z_PEN_DOWN])
        coordinates.append([center_x + radius, center_y, Z_PEN_DOWN])
        coordinates.append([center_x + radius, center_y, Z_PEN_UP])
        
    elif 'square' in request:
        size = 50
        half = size / 2
        coordinates.append([center_x - half, center_y - half, Z_PEN_UP])
        coordinates.append([center_x - half, center_y - half, Z_PEN_DOWN])
        coordinates.append([center_x + half, center_y - half, Z_PEN_DOWN])
        coordinates.append([center_x + half, center_y + half, Z_PEN_DOWN])
        coordinates.append([center_x - half, center_y + half, Z_PEN_DOWN])
        coordinates.append([center_x - half, center_y - half, Z_PEN_DOWN])
        coordinates.append([center_x - half, center_y - half, Z_PEN_UP])
        
    elif 'star' in request:
        radius_outer = 45
        radius_inner = 18
        coordinates.append([center_x, center_y + radius_outer, Z_PEN_UP])
        coordinates.append([center_x, center_y + radius_outer, Z_PEN_DOWN])
        for i in range(10):
            angle = math.pi/2 - (2 * math.pi * i / 10)
            radius = radius_outer if i % 2 == 0 else radius_inner
            x = center_x + radius * math.cos(angle)
            y = center_y + radius * math.sin(angle)
            coordinates.append([x, y, Z_PEN_DOWN])
        coordinates.append([center_x, center_y + radius_outer, Z_PEN_DOWN])
        coordinates.append([center_x, center_y + radius_outer, Z_PEN_UP])
        
    elif 'heart' in request:
        scale = 2
        coordinates.append([center_x, center_y + 15*scale, Z_PEN_UP])
        coordinates.append([center_x, center_y + 15*scale, Z_PEN_DOWN])
        for i in range(100):
            t = 2 * math.pi * i / 100
            x = center_x + scale * (16 * math.sin(t)**3)
            y = center_y + scale * (13 * math.cos(t) - 5 * math.cos(2*t) - 2 * math.cos(3*t) - math.cos(4*t))
            coordinates.append([x, y, Z_PEN_DOWN])
        coordinates.append([center_x, center_y + 15*scale, Z_PEN_DOWN])
        coordinates.append([center_x, center_y + 15*scale, Z_PEN_UP])
        
    elif 'triangle' in request:
        size = 50
        h = size * 0.866
        coordinates.append([center_x, center_y - h/2, Z_PEN_UP])
        coordinates.append([center_x, center_y - h/2, Z_PEN_DOWN])
        coordinates.append([center_x + size/2, center_y + h/2, Z_PEN_DOWN])
        coordinates.append([center_x - size/2, center_y + h/2, Z_PEN_DOWN])
        coordinates.append([center_x, center_y - h/2, Z_PEN_DOWN])
        coordinates.append([center_x, center_y - h/2, Z_PEN_UP])
        
    else:
        coordinates.append([center_x - 30, center_y, Z_PEN_UP])
        coordinates.append([center_x - 30, center_y, Z_PEN_DOWN])
        coordinates.append([center_x + 30, center_y, Z_PEN_DOWN])
        coordinates.append([center_x + 30, center_y, Z_PEN_UP])
    
    return validate_coordinates(coordinates)

def preview_coordinates(coordinates):
    """Create 3D visualization showing trapezoidal workspace"""
    if not coordinates:
        return None
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    
    workspace_x = [X_MIN, X_MAX, X_MAX, X_MIN, X_MIN]
    workspace_y = [Y_TOP_LEFT, Y_TOP_RIGHT, Y_BOTTOM_RIGHT, Y_BOTTOM_LEFT, Y_TOP_LEFT]
    workspace_z = [Z_PEN_DOWN] * 5
    ax.plot(workspace_x, workspace_y, workspace_z, 'gray', linestyle='--', linewidth=1, label='Workspace')
    
    pen_down = []
    pen_up = []
    
    for x, y, z in coordinates:
        if z == Z_PEN_DOWN:
            pen_down.append([x, y, z])
        else:
            pen_up.append([x, y, z])
    
    if pen_down:
        pen_down = np.array(pen_down)
        ax.plot(pen_down[:, 0], pen_down[:, 1], pen_down[:, 2], 
                'b-', linewidth=2, label='Drawing')
    
    if pen_up:
        pen_up = np.array(pen_up)
        ax.scatter(pen_up[:, 0], pen_up[:, 1], pen_up[:, 2], 
                   c='red', marker='o', s=20, label='Pen Up')
    
    start = coordinates[0]
    end = coordinates[-1]
    ax.scatter(*start, c='green', marker='*', s=200, label='Start', zorder=5)
    ax.scatter(*end, c='red', marker='X', s=200, label='End', zorder=5)
    
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')
    ax.set_title('Robot Path Preview (Trapezoidal Workspace)')
    ax.legend()
    
    ax.set_xlim(X_MIN - 10, X_MAX + 10)
    ax.set_ylim(Y_BOTTOM_RIGHT - 10, Y_TOP_LEFT + 10)
    ax.set_zlim(Z_PEN_DOWN - 10, Z_PEN_UP + 10)
    
    return fig

def send_coordinates_to_robot(coordinates, host='IP address', port=port number):
    """Send coordinates to THL 500 robot via TCP/IP"""
    max_retries = 3
    retry_delay = 2
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for attempt in range(max_retries):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(30)
                
                status_text.info(f"🔌 Connecting to {host}:{port} (attempt {attempt+1}/{max_retries})...")
                s.connect((host, port))
                status_text.success("✅ Connection established")
                
                try:
                    s.settimeout(10)
                    response = s.recv(1024).decode().strip()
                    logger.info(f"Received: {response}")
                except socket.timeout:
                    logger.warning("No initial response, continuing...")
                
                s.settimeout(30)
                
                total = len(coordinates)
                for idx, (x, y, z) in enumerate(coordinates):
                    cmd = f"{x:.3f},{y:.3f},{z:.3f}\r "
                    s.sendall(cmd.encode('ascii'))
                    
                    progress = (idx + 1) / total
                    progress_bar.progress(progress)
                    status_text.info(f"📤 Sending point {idx+1}/{total}: ({x:.1f}, {y:.1f}, {z:.1f})")
                    
                    try:
                        s.settimeout(15)
                        response = s.recv(1024).decode().strip()
                        if response != "OK":
                            logger.warning(f"Unexpected response: {response}")
                    except socket.timeout:
                        logger.warning("Timeout waiting for response")
                
                status_text.info("🏁 Sending end command...")
                s.sendall(b"-999.000,0.000,0.000\r")
                
                try:
                    response = s.recv(1024).decode().strip()
                    logger.info(f"Final response: {response}")
                except:
                    pass
                
                progress_bar.progress(1.0)
                status_text.success("✅ Communication completed successfully!")
                return True
                
        except ConnectionRefusedError:
            status_text.error(f"❌ Connection refused. Is the robot on?")
        except socket.timeout:
            status_text.error("⏱️ Connection timed out")
        except Exception as e:
            status_text.error(f"❌ Error: {e}")
        
        if attempt < max_retries - 1:
            time.sleep(retry_delay)
    
    status_text.error(f"❌ Failed after {max_retries} attempts")
    return False


st.title("🤖 Toshiba THL-500 Robot Controller")
st.markdown("*AI-Powered Coordinate Generation with Groq*")

with st.sidebar:
    st.header("⚙️ Configuration")
    
    groq_api_key = st.text_input(
        "Groq API Key", 
        type="password",
        help="Get your free key at https://console.groq.com/"
    )
    
    if not groq_api_key:
        st.warning("👆 Get your FREE Groq API key:")
        st.markdown("1. Go to [console.groq.com](https://console.groq.com/)")
        st.markdown("2. Sign up (30 seconds)")
        st.markdown("3. Create API key")
        st.markdown("4. Paste it above ☝️")
    
    st.markdown("---")
    
    st.subheader("🔌 Robot Connection")
    robot_ip = st.text_input("Robot IP Address", value="IP address")
    robot_port = st.number_input("Robot Port", value=1001, min_value=1, max_value=65535)
    
    st.markdown("---")
    
    st.subheader("📐 Workspace Info")
    st.text(f"X: {X_MIN} to {X_MAX} mm")
    st.text(f"Y: ~{Y_BOTTOM_LEFT} to ~{Y_TOP_LEFT} mm")
    st.text(f"Z: {Z_PEN_DOWN} (down) / {Z_PEN_UP} (up)")
    st.caption("⚠️ Trapezoidal workspace")

col1, col2 = st.columns([1, 1])

with col1:
    st.header("💬 What should the robot draw?")
    
    st.subheader("Quick Templates")
    template_cols = st.columns(4)
    
    with template_cols[0]:
        if st.button("✍️ Write 'Ali'", use_container_width=True):
            st.session_state.user_prompt = "Write the text 'Ali' in single-stroke style"
    
    with template_cols[1]:
        if st.button("⭐ Star", use_container_width=True):
            st.session_state.user_prompt = "Draw a 5-pointed star"
    
    with template_cols[2]:
        if st.button("❤️ Heart", use_container_width=True):
            st.session_state.user_prompt = "Draw a heart shape"
    
    with template_cols[3]:
        if st.button("🔵 Circle", use_container_width=True):
            st.session_state.user_prompt = "Draw a circle"
    
    user_prompt = st.text_area(
        "Or describe what you want to draw:",
        value=st.session_state.get('user_prompt', ''),
        height=100,
        placeholder="Example: Draw a square, Write 'Hello', Draw a triangle"
    )
    
    col_ai, col_fallback = st.columns(2)
    
    with col_ai:
        if st.button("🎨 Generate with AI", type="primary", use_container_width=True):
            if not groq_api_key:
                st.error("⚠️ Please enter your Groq API key in the sidebar!")
            elif not user_prompt:
                st.warning("⚠️ Please describe what you want to draw!")
            else:
                coords = generate_coordinates_with_groq(user_prompt, groq_api_key)
                if coords:
                    st.session_state.coordinates = coords
                    st.session_state.history.append({
                        'prompt': user_prompt,
                        'coordinates': coords,
                        'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
                    })
                    st.success(f"✅ Generated {len(coords)} coordinate points!")
                    st.rerun()
    
    with col_fallback:
        if st.button("⚡ Use Fallback Pattern", use_container_width=True):
            if not user_prompt:
                st.warning("⚠️ Please describe what you want to draw!")
            else:
                coords = generate_fallback_pattern(user_prompt)
                st.session_state.coordinates = coords
                st.success(f"✅ Generated {len(coords)} coordinate points!")
                st.rerun()

with col2:
    st.header("👁️ Preview")
    
    if st.session_state.coordinates:
        stat_cols = st.columns(3)
        with stat_cols[0]:
            st.metric("Total Points", len(st.session_state.coordinates))
        with stat_cols[1]:
            pen_down_count = sum(1 for c in st.session_state.coordinates if c[2] == Z_PEN_DOWN)
            st.metric("Drawing Points", pen_down_count)
        with stat_cols[2]:
            st.metric("Move Points", len(st.session_state.coordinates) - pen_down_count)
        
        fig = preview_coordinates(st.session_state.coordinates)
        if fig:
            st.pyplot(fig)
        
        action_cols = st.columns(2)
        with action_cols[0]:
            if st.button("📤 Send to Robot", type="primary", use_container_width=True):
                success = send_coordinates_to_robot(
                    st.session_state.coordinates,
                    robot_ip,
                    robot_port
                )
                if success:
                    st.balloons()
        
        with action_cols[1]:
            coords_json = json.dumps(st.session_state.coordinates, indent=2)
            st.download_button(
                "💾 Download JSON",
                coords_json,
                "coordinates.json",
                "application/json",
                use_container_width=True
            )
        
        with st.expander("📋 View Raw Coordinates"):
            st.json(st.session_state.coordinates[:10])
            if len(st.session_state.coordinates) > 10:
                st.info(f"... and {len(st.session_state.coordinates) - 10} more points")
    else:
        st.info("👆 Generate coordinates using AI or fallback to see the preview here!")

if st.session_state.history:
    st.markdown("---")
    st.header("📜 Generation History")
    
    for idx, item in enumerate(reversed(st.session_state.history[-5:])):
        with st.expander(f"🕐 {item['timestamp']} - {item['prompt'][:50]}..."):
            st.write(f"**Points:** {len(item['coordinates'])}")
            if st.button(f"🔄 Reload", key=f"reload_{idx}"):
                st.session_state.coordinates = item['coordinates']
                st.rerun()

                