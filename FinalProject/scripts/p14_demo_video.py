"""p14_demo_video.py — 데모 영상(MP4) 만들기: 테스트 영상(학습에 안 쓴 친구 영상) 위에 뼈대·예측 라벨·확신도·창별 타임라인을 표시.
필요: checkpoints/final_cnn.pth (p11), data/test_keypoints (p1), data/demo_landmarks (p12). 실행: python scripts/p14_demo_video.py"""
import sys, subprocess
from pathlib import Path
import numpy as np, cv2, torch
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p6_experiments as E
from p2_create_dataset import load_raw_keypoints

ROOT = E.RESULTS_DIR.parent
W, H, FPS = 720, 1280, 30
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
NAMES = {"jumping_jack": "Jumping Jack", "lunge": "Lunge", "squat": "Squat"}
COL = {"jumping_jack": (232, 163, 61), "lunge": (111, 168, 220), "squat": (11, 95, 193)}   # RGB
GREEN, RED = (46, 160, 67), (214, 69, 69)
EDGES = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(25,27),(27,29),(29,31),(27,31),(24,26),(26,28),(28,30),(30,32),(28,32)]
ORDER = ["squat_test_01_front", "squat_test_02_45", "lunge_test_01_front", "lunge_test_02_45", "jumpingjack_test_01_front", "jumpingjack_test_02_45"]

def font(s): return ImageFont.truetype(FONT, s)

def rgba_panel(draw_fn, size):
    im = Image.new("RGBA", size, (0, 0, 0, 0)); draw_fn(ImageDraw.Draw(im)); return np.array(im)

def blend(frame, rgba, x, y):
    h, w = rgba.shape[:2]; roi = frame[y:y+h, x:x+w]
    a = rgba[:, :, 3:4].astype(np.uint16)
    roi[:] = ((rgba[:, :, 2::-1].astype(np.uint16) * a + roi.astype(np.uint16) * (255 - a)) // 255).astype(np.uint8)

def banner(prob, true_c):
    pred = E.CLASSES[int(prob.argmax())]; ok = pred == true_c
    def d(dr):
        dr.rounded_rectangle((0, 0, W - 40, 250), 22, fill=(255, 255, 255, 225))
        dr.text((24, 14), "예측  Prediction", font=font(22), fill=(90, 90, 90, 255))
        dr.text((24, 42), NAMES[pred], font=font(58), fill=COL[pred] + (255,))
        tag = "정답 O" if ok else "오답 X"
        dr.rounded_rectangle((W - 220, 28, W - 64, 82), 14, fill=(GREEN if ok else RED) + (255,))
        dr.text((W - 196, 34), tag, font=font(30), fill=(255, 255, 255, 255))
        dr.text((W - 236, 92), f"실제: {NAMES[true_c]}", font=font(22), fill=(70, 70, 70, 255))
        for i, c in enumerate(E.CLASSES):
            y = 140 + i * 34
            dr.text((24, y - 2), NAMES[c], font=font(22), fill=(60, 60, 60, 255))
            dr.rounded_rectangle((200, y + 4, W - 140, y + 26), 8, fill=(225, 229, 235, 255))
            x1 = 200 + int((W - 340) * float(prob[i]))
            if x1 > 208: dr.rounded_rectangle((200, y + 4, x1, y + 26), 8, fill=COL[c] + (255,))
            dr.text((W - 128, y - 2), f"{prob[i]*100:4.0f}%", font=font(22), fill=(60, 60, 60, 255))
    return rgba_panel(d, (W - 40, 252))

def timeline(probs, n_frames, true_c):
    def d(dr):
        dr.rounded_rectangle((0, 0, W - 40, 96), 18, fill=(255, 255, 255, 225))
        dr.text((20, 8), "30프레임 창별 예측 (빨간 테두리 = 오답)", font=font(20), fill=(70, 70, 70, 255))
        x0, x1 = 20, W - 60
        for k, p in enumerate(probs):
            s, e = k * E.STRIDE, min(k * E.STRIDE + E.STRIDE, n_frames) if k < len(probs) - 1 else n_frames
            a, b = x0 + (x1 - x0) * s / n_frames, x0 + (x1 - x0) * e / n_frames
            c = E.CLASSES[int(p.argmax())]
            dr.rectangle((a, 44, b - 1, 80), fill=COL[c] + (255,), outline=(RED + (255,)) if c != true_c else None, width=3)
    return rgba_panel(d, (W - 40, 96))

def title_card(lines, n):
    im = Image.new("RGB", (W, H), (11, 40, 90)); dr = ImageDraw.Draw(im)
    y = 430
    for txt, s, col in lines:
        tw = dr.textlength(txt, font=font(s)); dr.text(((W - tw) / 2, y), txt, font=font(s), fill=col); y += int(s * 1.6)
    f = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR); return [f] * n

def main():
    ck = torch.load(ROOT / "checkpoints" / "final_cnn.pth", map_location="cpu")
    model = E.ActionCNN(num_classes=3); model.load_state_dict(ck["state_dict"]); model.eval()
    out = ROOT / "demo" / "demo.mp4"; out.parent.mkdir(exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    for f in title_card([("동작 분류 데모", 56, (255, 255, 255)), ("Squat · Lunge · Jumping Jack", 34, (200, 220, 255)),
                         ("학습에 쓰지 않은 테스트 영상", 28, (200, 220, 255))], FPS * 3):
        ff.stdin.write(f.tobytes())
    for name in ORDER:
        c = next(cc for cc in E.CLASSES if name.startswith(cc.replace("_", "")))
        m = load_raw_keypoints(ROOT / "data" / "test_keypoints" / c / f"{name}.npz").astype(np.float32)
        X = E.windows(m)
        with torch.no_grad(): probs = torch.softmax(model(torch.from_numpy(X)), 1).numpy()
        lm = np.load(ROOT / "data" / "demo_landmarks" / f"{name}.npy")
        cap = cv2.VideoCapture(str(ROOT / "data" / "test_videos" / c / f"{name}.mp4")); n = int(cap.get(7))
        view = "정면" if "front" in name else "45°"
        for f in title_card([(f"{NAMES[c]}", 60, (255, 255, 255)), (f"테스트 영상 · {view}", 30, (200, 220, 255))], FPS):
            ff.stdin.write(f.tobytes())
        banners = [banner(p, c) for p in probs]; tl = timeline(probs, n, c)
        for i in range(n):
            ok, fr = cap.read()
            if not ok: break
            fr = cv2.resize(fr, (W, H))
            if i < len(lm) and not np.isnan(lm[i]).any():
                pts = (lm[i, :, :2] * [W, H]).astype(int)
                for a, b in EDGES: cv2.line(fr, tuple(pts[a]), tuple(pts[b]), (255, 255, 255), 5, cv2.LINE_AA)
                for a, b in EDGES: cv2.line(fr, tuple(pts[a]), tuple(pts[b]), (193, 95, 11), 3, cv2.LINE_AA)
                for j in range(11, 33): cv2.circle(fr, tuple(pts[j]), 5, (255, 255, 255), -1, cv2.LINE_AA)
            k = min(i // E.STRIDE, len(probs) - 1)
            wrong = E.CLASSES[int(probs[k].argmax())] != c
            blend(fr, banners[k], 20, 20)
            blend(fr, tl, 20, H - 116)
            x = 20 + 20 + int((W - 80) * i / n); cv2.line(fr, (x, H - 76), (x, H - 32), (30, 30, 30), 3)
            if wrong: cv2.rectangle(fr, (4, 4), (W - 5, H - 5), (69, 69, 214), 10)
            ff.stdin.write(fr.tobytes())
    ff.stdin.close(); ff.wait(); print("saved", out)

if __name__ == "__main__":
    main()
