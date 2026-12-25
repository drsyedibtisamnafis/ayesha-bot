"""
prepare_avatar.py - turn new face photos into talking-avatar photos (run ONCE per new look).

Put 1-4 portrait photos (face looking at the camera, mouth closed, shoulders visible,
about 736x1309 or any portrait size) into the folder  avatar_photos/  and run:

    pip install mediapipe
    python prepare_avatar.py

It writes avatar_1.jpg, avatar_1_mask.png, ... and avatar_faces.json (478 face points per photo,
measured with Google's free MediaPipe face landmarker; the mask cuts the person out so a free
photo can be put behind her). Commit/upload these files with the bot code. Then every Reel uses
these photos (a different one each post).
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
MODELS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "selfie_multiclass.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
}


def _model(name):
    for d in (BASE / "talks_src", BASE / "models"):
        if (d / name).exists() and (d / name).stat().st_size > 100_000:
            return d / name
    d = BASE / "models"
    d.mkdir(exist_ok=True)
    print(f"downloading {name} ...")
    urllib.request.urlretrieve(MODELS[name], d / name)
    return d / name


def main(src_dir="avatar_photos", prefix="", max_side=1309):
    """prefix="ahmed_" -> ahmed_avatar_1.jpg ... + ahmed_faces.json (for a second channel)."""
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    src = BASE / src_dir
    photos = sorted(p for p in src.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    if not photos:
        sys.exit(f"Put your photos into {src}/ first.")
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(_model("face_landmarker.task"))), num_faces=1))
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=str(_model("selfie_multiclass.tflite"))),
        output_category_mask=False, output_confidence_masks=True))
    faces = []
    for k, p in enumerate(photos[:8], 1):
        im = Image.open(p).convert("RGB")
        sc = max_side / max(im.size)
        if sc < 1:
            im = im.resize((round(im.width * sc), round(im.height * sc)), Image.LANCZOS)
        arr = np.asarray(im)
        mimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
        res = lm.detect(mimg)
        if not res.face_landmarks:
            print(f"  {p.name}: no face found - skipped (use a clear, front-facing photo)")
            continue
        pts = [[round(q.x * im.width, 1), round(q.y * im.height, 1)] for q in res.face_landmarks[0]]
        conf = seg.segment(mimg).confidence_masks           # 0 = background, 1.. = person parts
        bg = np.squeeze(np.asarray(conf[0].numpy_view(), np.float32))
        person = np.clip(1.0 - bg, 0, 1)
        try:     # finer, cleaner edges (cap, beard, hijab) with the free ISNet model, if installed
            from rembg import new_session, remove
            global _RB
            _RB = globals().get("_RB") or new_session("isnet-general-use")
            person = np.asarray(remove(im, session=_RB, only_mask=True).convert("L"), np.float32) / 255
        except Exception as e:
            print(f"  (ISNet cut-out not used: {e}; MediaPipe mask kept)")
        name = f"{prefix}avatar_{k}.jpg"
        im.save(BASE / name, quality=94)
        Image.fromarray((person * 255).astype(np.uint8)).save(BASE / f"{prefix}avatar_{k}_mask.png")
        faces.append(dict(file=name, size=[im.width, im.height], pts=pts, mask=f"{prefix}avatar_{k}_mask.png"))
        print(f"  {p.name} -> {name}  ({len(pts)} face points)")
    lm.close()
    seg.close()
    if not faces:
        sys.exit("No usable photos.")
    out = f"{prefix}faces.json" if prefix else "avatar_faces.json"
    (BASE / out).write_text(json.dumps(faces))
    print(f"OK: {len(faces)} photo(s) ready in {out}")


if __name__ == "__main__":
    main(*(sys.argv[1:3] or []))     # python prepare_avatar.py [photo_folder] [prefix]
