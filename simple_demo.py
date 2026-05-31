"""
MediaPipe手部关键点检测
"""
import cv2
import mediapipe as mp
import time

print("="*50)
print("🖐️ MediaPipe 手部关键点检测 - 优化版")
print("="*50)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.8,    # 提高置信度
    min_tracking_confidence=0.6
)
print("✅ 模型加载成功！")

finger_tips = [4, 8, 12, 16, 20]
finger_pips = [3, 6, 10, 14, 18]
finger_mcps = [2, 5, 9, 13, 17]

def is_finger_extended(hand_landmarks, tip_idx, pip_idx, mcp_idx, handedness):
    """判断单根手指是否张开（优化版）"""
    tip = hand_landmarks.landmark[tip_idx]
    pip = hand_landmarks.landmark[pip_idx]
    mcp = hand_landmarks.landmark[mcp_idx]
    
    # 拇指特殊判断
    if tip_idx == 4:
        if handedness == "Right":
            return tip.x < pip.x
        else:
            return tip.x > pip.x
    
    # 其他四指：指尖在PIP关节上方
    return tip.y < pip.y

def count_fingers(hand_landmarks, handedness):
    """统计手指数量（优化版）"""
    count = 0
    for i in range(5):
        if is_finger_extended(hand_landmarks, finger_tips[i], finger_pips[i], finger_mcps[i], handedness):
            count += 1
    return count

gestures = {
    0: "Fist ✊",
    1: "Index ☝️",
    2: "Peace ✌️",
    3: "Three 🤟",
    4: "Four 🖖",
    5: "Open 🖐️"
}

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(1)

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

recording = False
out = None
prev_time = time.time()

print("✅ 启动成功！")
print("🎥 r:录制 | s:截图 | q:退出")
print("📋 手势: Fist / Index / Peace / Three / Four / Open")
print()

while cap.isOpened():
    success, image = cap.read()
    if not success:
        break
    
    image = cv2.flip(image, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_rgb.flags.writeable = False
    results = hands.process(image_rgb)
    image_rgb.flags.writeable = True
    image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    
    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness_info in zip(results.multi_hand_landmarks, results.multi_handedness):
            handedness = handedness_info.classification[0].label
            color = (0, 255, 0) if handedness == "Left" else (255, 100, 100)
            
            # 绘制骨架
            mp_drawing.draw_landmarks(
                image, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.DrawingSpec(color=color, thickness=2, circle_radius=4),
                mp_drawing_styles.DrawingSpec(color=color, thickness=2)
            )
            
            # 手指计数
            finger_count = count_fingers(hand_landmarks, handedness)
            gesture = gestures.get(finger_count, f"{finger_count} fingers")
            hand_label = "L" if handedness == "Left" else "R"
            
            # 绘制指尖（张开=绿色，弯曲=红色）
            for i in range(5):
                lm = hand_landmarks.landmark[finger_tips[i]]
                cx, cy = int(lm.x * w), int(lm.y * h)
                extended = is_finger_extended(hand_landmarks, finger_tips[i], finger_pips[i], finger_mcps[i], handedness)
                tip_color = (0, 255, 0) if extended else (0, 0, 255)
                cv2.circle(image, (cx, cy), 12, tip_color, -1)
                cv2.putText(image, str(i+1), (cx-5, cy-15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
            
            # 手势标签
            wrist = hand_landmarks.landmark[0]
            tx, ty = int(wrist.x * w) - 80, int(wrist.y * h) - 40
            cv2.rectangle(image, (tx-10, ty-35), (tx+250, ty+10), (0,0,0), -1)
            cv2.putText(image, f"{hand_label} Hand: {gesture} ({finger_count})", (tx, ty),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    
    # 信息栏
    hand_count = len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0
    fps = int(1 / (time.time() - prev_time + 1e-7))
    prev_time = time.time()
    
    cv2.rectangle(image, (0, 0), (w, 45), (0,0,0), -1)
    cv2.putText(image, f"FPS: {fps} | Hands: {hand_count}", (15, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(image, "r:REC | s:Save | q:Quit", (w-250, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    if recording:
        cv2.circle(image, (30, h-30), 12, (0, 0, 255), -1)
        cv2.putText(image, "REC", (50, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if out:
            out.write(image)
    
    cv2.imshow("MediaPipe Hand Detection - Optimized", image)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("r"):
        recording = not recording
        if recording:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(f"demo_{time.strftime('%H%M%S')}.mp4", fourcc, 20, (w, h))
            print("🔴 录制中...")
        else:
            out.release()
            print("⏹️ 录制完成！")
    elif key == ord("s"):
        filename = f"screenshot_{time.strftime('%H%M%S')}.png"
        cv2.imwrite(filename, image)
        print(f"📸 已保存: {filename}")

cap.release()
if out:
    out.release()
cv2.destroyAllWindows()
hands.close()
print("✅ 退出")