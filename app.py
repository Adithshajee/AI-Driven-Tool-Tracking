from flask import Flask, render_template, request, jsonify, redirect, url_for, session, Response
from flask_mail import Mail, Message # ⬅️ ADDED: Required for email alerts
from PIL import Image, ImageDraw, ImageFont
import io
import time
import base64
import os # ⬅️ ADDED: Required for saving temporary image alerts
import threading # ⬅️ ADDED: Required for asynchronous execution
from typing import List, Dict, Any, Optional
from verifier import ModelVerifier, DetectionResult, TOOL_CLASSES, SLOT_OFFSET 

# --- Configuration & Initialization ---
app = Flask(__name__)
app.secret_key = 'super_secret_key_for_session' 

# --- Hardcoded Credentials (Unchanged) ---
VALID_USERNAME = "admin"
VALID_PASSWORD = "password123"

# --- 📧 EMAIL CONFIGURATION 📧 ---
# NOTE: Using your provided credentials. 
app.config['MAIL_SERVER'] = 'smtp.gmail.com' 
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USERNAME'] = 'adideva12345@gmail.com' 
app.config['MAIL_PASSWORD'] = 'cxvj vguq rhpi xzha' # Your App Password
app.config['MAIL_DEFAULT_SENDER'] = 'adideva12345@gmail.com' 

ALERT_RECIPIENT = 'adiths.22.beai@acharya.ac.in' # Receiver address

# Folder for temporary alert images
TEMP_FOLDER = 'temp_alerts'
if not os.path.exists(TEMP_FOLDER):
    os.makedirs(TEMP_FOLDER)

mail = Mail(app)

# --- Model Verifier Initialization ---
try:
    verifier = ModelVerifier(
        model_path='best.pt', 
        labels_file='labels_reference.txt', 
        reference_txt='reference_all_correct.txt'
    )
    MODEL_INITIALIZED = True
    print("✅ Model Verifier Initialized Successfully.")
except Exception as e:
    MODEL_INITIALIZED = False
    verifier = None
    print(f"❌ FATAL: Model Verifier failed to initialize: {e}")
    
# --- Global State for Demo Purposes ---
DUMMY_LOGS = []
MODEL_METRICS = {
    'Precision': 0.88, 'Recall': 0.92, 'mAP50': 0.95, 'FPS': 15,
    'Class Distribution': [('Tool A', 1500), ('Tool B', 1200), ('Slot', 5000)]
}

# --- 📧 ASYNCHRONOUS EMAIL UTILITY FUNCTION 📧 ---
def _send_async_email(app, msg, image_path):
    """Internal function to handle the actual network sending and file cleanup in a background thread."""
    with app.app_context():
        try:
            mail.send(msg)
            print(f"📧 Email alert sent successfully for attachment {image_path}.")
        except Exception as e:
            print(f"❌ Failed to send email alert: {e}")
        finally:
            # Clean up the temporary file regardless of success
            if image_path and os.path.exists(image_path):
                os.remove(image_path)
                print(f"🗑️ Cleaned up temporary file: {image_path}")


def send_alert_email(subject: str, body: str, image_path: Optional[str] = None):
    """Starts a new thread to send the email, preventing delay in the main thread."""
    
    # 1. Prepare the Message Object
    msg = Message(
        subject,
        recipients=[ALERT_RECIPIENT],
        body=body
    )
    
    # 2. Attach the image data before passing to the thread
    if image_path and os.path.exists(image_path):
        try:
            with open(image_path, 'rb') as fp:
                # Attach file content to the message object
                msg.attach("alert_image.jpeg", "image/jpeg", fp.read())
        except Exception as e:
            print(f"⚠️ Warning: Could not attach image {image_path}: {e}")
            # Do not proceed with threaded sending if attachment failed (optional cleanup added below)
            if image_path and os.path.exists(image_path):
                 os.remove(image_path)
            return

    # 3. Start the Sending Process on a new Thread (KEY TO AVOID DELAY)
    thr = threading.Thread(target=_send_async_email, args=[app, msg, image_path])
    thr.start()
    print("🚦 Email process started asynchronously. Detection thread continues.")


# --- Utility Functions (draw_detections and process_detections_for_dashboard) ---

def draw_detections(image: Image.Image, detections: List[DetectionResult]) -> Image.Image:
    """Draws bounding boxes and labels onto the image."""
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except IOError:
        font = ImageFont.load_default()

    for det in detections:
        x1, y1, x2, y2 = det.box
        confidence = det.confidence
        full_class_name = det.class_name
        
        box_color = "yellow"
        if full_class_name.endswith("_correct"):
            box_color = "green"
        elif full_class_name.endswith("_misplaced"):
            box_color = "red"
        elif full_class_name.endswith("_missing"):
            continue

        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=3)
        label = f"{full_class_name.replace('_', ' ').title()} ({confidence:.2f})"
        draw.text((x1, max(0, y1 - 25)), label, fill=box_color, font=font, stroke_width=1, stroke_fill="black")

    return image

def process_detections_for_dashboard(detections: List[DetectionResult]) -> Dict[str, Any]:
    """Processes raw detections into summary statistics for the dashboard."""
    summary = {
        'total_tools': len(TOOL_CLASSES),
        'correct': 0,
        'misplaced': 0,
        'missing': 0,
        'tool_slots': {}
    }
    
    tool_map = {i: verifier.class_names[i] for i in TOOL_CLASSES} if verifier else {}
    
    for tool_cls in TOOL_CLASSES:
        tool_name = tool_map.get(tool_cls, f'Unknown Tool {tool_cls}')
        summary['tool_slots'][tool_cls] = {
            'expected_tool': tool_name,
            'detected_tool': 'None',
            'status': 'Empty Slot',
            'status_code': 0, 
            'box': [0,0,0,0]
        }

    for det in detections:
        tool_cls = det.class_id
        tool_name = tool_map.get(tool_cls, f'Unknown Tool {tool_cls}')
        
        if det.class_name.endswith("_correct"):
            status_text = 'Correct Placement'
            status_code = 1
            summary['correct'] += 1
        elif det.class_name.endswith("_misplaced"):
            status_text = 'Misplaced'
            status_code = 2
            summary['misplaced'] += 1
        elif det.class_name.endswith("_missing"):
            status_text = 'Missing'
            status_code = 3
            summary['missing'] += 1
        else: 
            status_text = 'Unmapped Detection'
            status_code = 2
            summary['misplaced'] += 1
            
        if tool_cls in summary['tool_slots']:
            summary['tool_slots'][tool_cls].update({
                'detected_tool': det.class_name.split('_')[0] if status_code != 3 else 'None',
                'status': status_text,
                'status_code': status_code,
                'box': det.box
            })
            
            DUMMY_LOGS.append({
                'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                'slot': f'Slot {SLOT_OFFSET + tool_cls}',
                'expected': tool_name,
                'detected': det.class_name.split('_')[0] if status_code != 3 else 'None',
                'state': status_code,
                'status': status_text
            })
            if len(DUMMY_LOGS) > 100: DUMMY_LOGS.pop(0) 

    return summary

# --- Routes ---

@app.before_request
def check_authentication():
    """Enforces login for all pages except login and static files."""
    if request.path not in ['/login', '/', '/static/'] and not request.path.startswith('/static/'):
        if not session.get('logged_in'):
            return redirect(url_for('login'))

@app.route('/')
def index():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    return redirect(url_for('realtime_detection'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        data = request.get_json() 
        if data is None:
            return jsonify({'success': False, 'message': 'Invalid data format (Expected JSON)'}), 400

        username = data.get('username', '').strip()
        password = data.get('password', '').strip()
        
        if username == VALID_USERNAME and password == VALID_PASSWORD:
            session['logged_in'] = True
            return jsonify({'success': True, 'redirect': url_for('realtime_detection')})
        else:
            return jsonify({'success': False, 'message': 'Invalid Credentials'}), 401
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    return redirect(url_for('login'))

@app.route('/realtime')
def realtime_detection():
    if not MODEL_INITIALIZED:
        return render_template('error.html', message="Model failed to initialize. Check server logs."), 503
    return render_template('realtime.html')

@app.route('/api/detect_frame', methods=['POST'])
def detect_frame():
    if not verifier:
        return jsonify({"error": "Model not ready"}), 503
    
    alert_image_path = None 
    
    try:
        data = request.json
        img_data = data['image'].split(',')[1] 
        conf_threshold = float(data.get('conf_threshold', 0.5))

        image_bytes = base64.b64decode(img_data)
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        # 1. Detection and Annotation (Fast operations)
        detections = verifier.verify(image, conf_threshold)
        annotated_image = draw_detections(image.copy(), detections)

        # 2. Generate Summary Data
        summary = process_detections_for_dashboard(detections)
        total_issues = summary['misplaced'] + summary['missing']
        
        # 3. ⭐ ASYNCHRONOUS ALERT TRIGGER (KEY TO MINIMIZING DELAY) ⭐
        if total_issues > 0:
            # Save the annotated image locally (Fast, necessary preparation)
            timestamp = int(time.time())
            alert_image_path = os.path.join(TEMP_FOLDER, f"alert_{timestamp}.jpeg")
            annotated_image.save(alert_image_path, format="JPEG")
            
            issue_list = []
            for tool_cls, slot_data in summary['tool_slots'].items():
                if slot_data['status_code'] in [2, 3]: # 2=Misplaced, 3=Missing
                    issue_list.append(f"- {slot_data['expected_tool'].capitalize()}: {slot_data['status']}")
            
            subject = f"🚨 INVENTORY ALERT: {total_issues} Tool Issue(s) Detected!"
            body = (
                f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"Total Issues: {total_issues} (Missing: {summary['missing']}, Misplaced: {summary['misplaced']})\n\n"
                "Issue Details (Attachment included):\n" + "\n".join(issue_list) +
                "\n\nPlease check the dashboard immediately."
            )
            # Start mail sending in a background thread
            send_alert_email(subject, body, image_path=alert_image_path) 
        
        # 4. Convert Annotated Image back to Base64 for the Dashboard (Main thread continues immediately)
        buffered = io.BytesIO()
        annotated_image.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        
        return jsonify({
            'success': True,
            'annotated_image': f'data:image/jpeg;base64,{img_str}',
            'summary': summary
        })

    except Exception as e:
        print(f"Detection Error: {e}")
        # Ensure temporary file is cleaned up even if detection fails before sending
        if alert_image_path and os.path.exists(alert_image_path):
             os.remove(alert_image_path)
        return jsonify({"error": str(e)}), 500

# --- Static Dashboard Pages Routes (Unchanged) ---
@app.route('/toolboard_map')
def toolboard_map():
    dummy_detections = verifier.verify(Image.new('RGB', (640, 480)), 0.5) if verifier else []
    current_summary = process_detections_for_dashboard(dummy_detections)
    return render_template('toolboard_map.html', summary=current_summary)

@app.route('/event_history')
def event_history():
    sorted_logs = sorted(DUMMY_LOGS, key=lambda x: x['time'], reverse=True)
    return render_template('event_history.html', logs=sorted_logs)

@app.route('/analytics')
def analytics():
    return render_template('analytics.html', metrics=MODEL_METRICS)

@app.route('/model_performance')
def model_performance():
    return render_template('model_performance.html', metrics=MODEL_METRICS)

@app.route('/dataset_overview')
def dataset_overview():
    return render_template('dataset_overview.html', metrics=MODEL_METRICS)

@app.route('/settings')
def settings():
    return render_template('settings.html')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)