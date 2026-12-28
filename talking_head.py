"""Free "talking photo" for the Reel: makes one of Zoya's photos speak the voice-over.

Plain numpy + Pillow (no paid service, no GPU). Each photo comes with 478 face points
(measured once with Google's free MediaPipe face landmarker and saved in avatar_faces.json),
so the face is moved by its real structure instead of guessed boxes:
  * lips   - upper lip lifts, lower lip + chin + jaw drop, mouth opening with teeth/tongue,
             mouth corners pull in for "oo" and stretch for "ee"
  * face   - eyebrows lift on stressed words, cheeks + mouth corners rise into a smile
             at the end, natural blinks
  * head   - gentle nods with the speech + slow sway and breathing
  * spice  - every Reel uses a different photo (rotates) and a different "mood"
             (how much she smiles, how often her eyebrows move, how lively the head is)
Output: a PNG sequence of round badges that ffmpeg overlays on the Reel.
"""
from __future__ import annotations

import json
import math
import os
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BASE = Path(__file__).resolve().parent

# MediaPipe face-mesh point numbers
UP_IN = [191, 80, 81, 82, 13, 312, 311, 310, 415]
LO_IN = [95, 88, 178, 87, 14, 317, 402, 318, 324]
UP_OUT = [185, 40, 39, 37, 0, 267, 269, 270, 409]
LO_OUT = [146, 91, 181, 84, 17, 314, 405, 321, 375]
MID_UP = [78] + UP_IN + [308]
MID_LO = [78] + LO_IN + [308]
CORNERS = {61: -1, 78: -1, 291: 1, 308: 1}
CHIN = {152: 0.92, 148: 0.88, 377: 0.88, 176: 0.8, 400: 0.8, 18: 0.95, 200: 0.93, 199: 0.92,
        175: 0.92, 149: 0.6, 378: 0.6, 150: 0.4, 379: 0.4, 136: 0.25, 365: 0.25, 172: 0.1, 397: 0.1,
        57: 0.45, 287: 0.45, 43: 0.6, 273: 0.6, 106: 0.75, 335: 0.75, 182: 0.85, 406: 0.85}
CHEEKS = {205: 1.0, 425: 1.0, 50: 0.6, 280: 0.6, 207: 0.8, 427: 0.8, 216: 0.9, 436: 0.9}
BROWS = [70, 63, 105, 66, 107, 46, 53, 52, 65, 55, 300, 293, 334, 296, 336, 276, 283, 282, 295, 285]
BROW_INNER = {107, 55, 66, 65, 336, 285, 296, 295}
EYE_A_UP = [33, 246, 161, 160, 159, 158, 157, 173, 133]
EYE_A_LO = [33, 7, 163, 144, 145, 153, 154, 155, 133]
EYE_B_UP = [263, 466, 388, 387, 386, 385, 384, 398, 362]
EYE_B_LO = [263, 249, 390, 373, 374, 380, 381, 382, 362]
ANCHORS = [1, 2, 4, 5, 6, 168, 98, 327, 10, 151, 9, 234, 454, 127, 356, 93, 323, 132, 361,
           116, 345, 123, 352, 117, 346, 118, 347, 101, 330, 100, 329, 111, 340, 31, 261,
           228, 448, 229, 449, 230, 450, 129, 358, 64, 294, 108, 337, 69, 299] + EYE_A_UP + EYE_A_LO[1:-1] + EYE_B_UP + EYE_B_LO[1:-1]


# ---------------------------------------------------------------- audio -> motion
def _features(track, sr, fps, n):
    hop = sr / fps
    win = int(hop * 2)
    rms, cen = np.zeros(n), np.zeros(n)
    w = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1 / sr)
    band = (freqs > 150) & (freqs < 5000)
    for i in range(n):
        a = max(0, int(i * hop - win / 4))
        seg = track[a:a + win]
        if len(seg) < win:
            seg = np.pad(seg, (0, win - len(seg)))
        rms[i] = math.sqrt(float(np.mean(seg ** 2)))
        if rms[i] > 1e-4:
            spec = np.abs(np.fft.rfft(seg * w))
            cen[i] = float((spec[band] * freqs[band]).sum() / (spec[band].sum() + 1e-9))
    voiced = rms > 1e-3
    ref = np.percentile(rms[voiced], 92) if voiced.any() else 1.0
    loud = np.clip(rms / (ref + 1e-9), 0, 1.3)
    target = np.clip((loud - 0.07) / 0.85, 0, 1) ** 0.75
    open_ = np.zeros(n)
    for i in range(1, n):          # opens fast, closes a little slower (like real speech)
        k = 0.72 if target[i] > open_[i - 1] else 0.5
        open_[i] = open_[i - 1] + (target[i] - open_[i - 1]) * k
    c = cen.copy()
    if voiced.any():
        lo, hi = np.percentile(c[voiced], 15), np.percentile(c[voiced], 85)
        c = np.clip((c - lo) / (hi - lo + 1e-9), 0, 1)
    wid = np.where(open_ > 0.05, -1 + 2 * c, 0.0)   # -1 = "oo" (narrow) .. +1 = "ee" (wide)
    for i in range(1, n):
        wid[i] = wid[i - 1] + (wid[i] - wid[i - 1]) * 0.35
    slow = np.zeros(n)
    for i in range(1, n):
        slow[i] = slow[i - 1] + (loud[i] - slow[i - 1]) * 0.08
    return open_, wid, loud, slow


def _envelope(n, starts, rise, hold, fall, amps):
    e = np.zeros(n)
    for s, a in zip(starts, amps):
        for k in range(rise + hold + fall):
            i = s + k
            if i >= n:
                break
            v = k / rise if k < rise else 1.0 if k < rise + hold else 1 - (k - rise - hold) / fall
            e[i] = max(e[i], a * (0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, v)))))
    return e


# ---------------------------------------------------------------- helpers
def _sample(img, xs, ys):
    H, W = img.shape[:2]
    x0 = np.clip(np.floor(xs).astype(np.int32), 0, W - 2)
    y0 = np.clip(np.floor(ys).astype(np.int32), 0, H - 2)
    tx = np.clip(xs - x0, 0, 1)
    ty = np.clip(ys - y0, 0, 1)
    if img.ndim == 3:
        tx, ty = tx[..., None], ty[..., None]
    a = img[y0, x0] * (1 - tx) + img[y0, x0 + 1] * tx
    b = img[y0 + 1, x0] * (1 - tx) + img[y0 + 1, x0 + 1] * tx
    return a * (1 - ty) + b * ty


class _Field:
    """Smooth displacement field through control points (normalised Gaussian weights:
    never overshoots), evaluated on a coarse grid."""

    def __init__(self, ctrl, sigma, gx, gy):
        P = np.asarray(ctrl, np.float64)
        G = np.stack([gx.ravel(), gy.ravel()], 1)
        g2 = ((G[:, None, :] - P[None, :, :]) ** 2).sum(-1)
        Phi = np.exp(-g2 / (2 * sigma ** 2))
        self.Phi = (Phi / (Phi.sum(1, keepdims=True) + 0.05)).astype(np.float32)
        self.shape = gx.shape

    def eval(self, disp):
        return (self.Phi @ np.asarray(disp, np.float32)).reshape(self.shape + (2,))


def load_faces(acfg=None):
    """the photo list of this channel (config: avatar.faces_file, default avatar_faces.json)"""
    p = BASE / ((acfg or {}).get("faces_file") or "avatar_faces.json")
    return json.loads(p.read_text()) if p.exists() else []


def pick_photo(faces, acfg, now=None):
    """Different photo every Reel: rotates through the list by posting slot (morning/evening)."""
    if not faces:
        return None
    if acfg.get("photo_order", "rotate") == "random":
        return random.choice(faces)
    now = now or datetime.now(timezone(timedelta(hours=5, minutes=30)))
    slot = now.date().toordinal() * 2 + (1 if now.hour >= 13 else 0)
    return faces[slot % len(faces)]


# ---------------------------------------------------------------- free backdrop photo behind her
def pick_backdrop(acfg, rng):
    """Download one free photo (Unsplash, via picsum.photos - free for any use, no key) for behind her.
    A different one every Reel. Returns a PIL image or None (then her original room stays)."""
    if acfg.get("backdrop", "photos") != "photos":
        return None
    ids = [str(i) for i in acfg.get("backdrop_ids", [])]
    if not ids:
        return None
    rng.shuffle(ids)
    cache = BASE / "downloads" / "backdrops"
    cache.mkdir(parents=True, exist_ok=True)
    for pid in ids[:4]:
        f = cache / f"{pid}.jpg"
        try:
            if not f.exists() or f.stat().st_size < 5000:
                import requests
                r = requests.get(f"https://picsum.photos/id/{pid}/900/900", timeout=25)
                r.raise_for_status()
                f.write_bytes(r.content)
            im = Image.open(f).convert("RGB")
            print(f"   [avatar] backdrop: free photo #{pid}")
            return im
        except Exception as e:
            print(f"   [avatar] backdrop #{pid} failed: {e}")
    return None


# ---------------------------------------------------------------- the face rig
class FaceRig:
    def __init__(self, face, acfg, backdrop=None):
        src = Image.open(BASE / face["file"]).convert("RGB")
        pts = np.asarray(face["pts"], np.float64)
        if acfg.get("badge", "circle") == "cutout":
            # work at (about) the final size in the video: same look, much faster
            fh0 = float(np.linalg.norm(pts[152] - pts[[33, 133, 263, 362]].mean(0)))
            top0 = float(pts[:, 1].min()) - fh0 * float(acfg.get("cutout_head_room", 0.75))
            side0 = src.size[1] - top0
            sc = min(1.0, float(acfg.get("cutout_height", 760)) * 1.12 / side0)
            if sc < 0.98:
                src = src.resize((round(src.width * sc), round(src.height * sc)), Image.LANCZOS)
                pts = pts * np.array([src.width / face["size"][0], src.height / face["size"][1]])
        eA = pts[[33, 133]].mean(0)
        eB = pts[[263, 362]].mean(0)
        eu = (eB - eA) / np.linalg.norm(eB - eA)
        ev = np.array([-eu[1], eu[0]])
        mid = (eA + eB) / 2
        fh = float((pts[152] - mid) @ ev)                 # eyes -> chin
        self.eu, self.ev, self.fh = eu, ev, fh
        # crop (a bit bigger than the circle so the head can move); pad with edge pixels
        self.cutout = acfg.get("badge", "circle") == "cutout"
        c = mid + ev * fh * float(acfg.get("face_center", 0.42))
        self.vis = fh * float(acfg.get("face_zoom", 2.2))
        side = int(self.vis * 1.2)
        ox, oy = int(c[0] - side / 2), int(c[1] - side / 2)
        if self.cutout:
            # no circle: he is cut out from just above the head down to the bottom of the photo
            # (the photo's bottom edge = the bottom edge of the video, so the cut is never seen)
            top = float(pts[:, 1].min()) - fh * float(acfg.get("cutout_head_room", 0.75))
            side = int(src.size[1] - top)
            ox, oy = int(mid[0] - side / 2), int(top)
            self.vis = side
        arr = np.asarray(src).astype(np.float32)
        pad = side
        arr = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="symmetric")   # mirror (no streaks)
        self.img = arr[oy + pad:oy + pad + side, ox + pad:ox + pad + side].copy()
        # same photo with the eyes closed (optional, "<photo>_closed.jpg"): real eyelids for blinks
        self.closed = None
        cpath = BASE / (Path(face["file"]).stem + "_closed.jpg")
        if acfg.get("real_blink", True) and cpath.exists():
            try:
                ca = np.asarray(Image.open(cpath).convert("RGB").resize(src.size, Image.LANCZOS)).astype(np.float32)
                ca = np.pad(ca, ((pad, pad), (pad, pad), (0, 0)), mode="symmetric")
                self.closed = ca[oy + pad:oy + pad + side, ox + pad:ox + pad + side].copy()
            except Exception as e:
                print(f"   [avatar] closed-eye photo not used: {e}")
        # hand-gesture layers (optional, "<photo>_hand_a.png", _b, _c ...): same photo with a hand raised,
        # transparent except the hand / forearm. They are moved in and out in time with the speech.
        self.hands = []
        if acfg.get("hands", True):
            for hp in sorted(BASE.glob(Path(face["file"]).stem + "_hand_*.png")):
                try:
                    ha = np.asarray(Image.open(hp).convert("RGBA").resize(src.size, Image.LANCZOS)).astype(np.float32)
                    ha = np.pad(ha, ((pad, pad), (pad, pad), (0, 0)), mode="constant")
                    ha = ha[oy + pad:oy + pad + side, ox + pad:ox + pad + side].copy()
                    al = ha[..., 3] / 255.0
                    if al.max() < 0.5:
                        continue
                    ys_, xs_ = np.where(al > 0.5)
                    bot = ys_ >= ys_.max() - max(3, side // 60)
                    elbow_x = float(xs_[bot].mean())               # where the forearm enters at the bottom
                    top = ys_ <= np.percentile(ys_, 15)
                    hand_x = float(xs_[top].mean())                 # where the hand is
                    rgb_ = np.where(al[..., None] > 0.01, ha[..., :3], self.img)   # no dark fringe when moved
                    self.hands.append(dict(name=hp.stem.rsplit("_", 1)[-1], rgb=rgb_.astype(np.float32),
                                           pil=(Image.fromarray(np.clip(rgb_, 0, 255).astype(np.uint8)),
                                                Image.fromarray(al.astype(np.float32), "F")),
                                           a=al.astype(np.float32), y0=int(ys_.min()), y1=int(ys_.max()),
                                           elbow=(elbow_x, float(side) + 0.18 * float(side)), hand_x=hand_x))
                except Exception as e:
                    print(f"   [avatar] hand layer {hp.name} not used: {e}")
        self.ox, self.oy = ox, oy
        self.person = None                              # person mask (1 = her, 0 = room) if available
        if face.get("mask") and (BASE / face["mask"]).exists():
            m = np.asarray(Image.open(BASE / face["mask"]).convert("L").resize(src.size, Image.LANCZOS)).astype(np.float32) / 255
            if self.cutout:                             # fine matte (beard / kufi edges): keep it soft
                m = np.clip((m - 0.12) / 0.8, 0, 1)
            else:
                m = np.clip((m - 0.5) / 0.3, 0, 1)        # a little tighter: no room pixels at the hijab edge
                m = m * m * (3 - 2 * m)                 # crisp 0..1 (the model never says exactly 0)
            m = np.pad(m, pad, mode="symmetric")
            self.person = m[oy + pad:oy + pad + side, ox + pad:ox + pad + side].copy()
            # outside the photo (left/right) above the shoulders there is no real her: show the backdrop there
            W = src.size[0]
            X = ox + np.arange(side)
            Y = oy + np.arange(side)
            out_x = ((X < 0) | (X >= W)).astype(np.float32)
            out_x = np.convolve(np.pad(out_x, 6, mode="edge"), np.ones(13) / 13, "valid")
            keep = np.clip((Y - (pts[152][1] + 0.25 * fh)) / (0.35 * fh), 0, 1)   # shoulders may continue
            if self.cutout:      # nothing outside the real photo (no mirrored copies of him)
                Hs = src.size[1]
                in_y = ((Y >= 0) & (Y < Hs)).astype(np.float32)
                # shoulders reach the photo's sides: fade them out softly so no straight cut shows
                # body outline comes from the matte; only a soft fade very near the photo's side edges
                fw_ = 0.05 * W
                sf = np.clip(np.minimum(X, W - 1 - X) / fw_, 0, 1)
                oval = (sf * sf * (3 - 2 * sf))[None, :]
                self.person *= (1 - out_x[None, :]) * in_y[:, None] * oval
            else:
                self.person *= 1 - out_x[None, :] * (1 - keep[:, None])
        self.backdrop = None
        if self.cutout and self.person is not None:
            # clean edge colours: pixels at the edge get his own colour, not the grey studio wall
            m = self.person
            core = (m > 0.92).astype(np.float32)
            fg = self.img.copy()
            todo = m <= 0.92
            for r in (fh * 0.02, fh * 0.05, fh * 0.12, fh * 0.3):
                den = _boxblur(core, r)
                num = _boxblur(self.img * core[..., None], r)
                ok = todo & (den > 0.02)
                fg[ok] = num[ok] / den[ok][:, None]
                todo &= ~ok
            self.img = (self.img * core[..., None] + fg * (1 - core[..., None])).astype(np.float32)
            self.backdrop = self.img.copy()             # = "cut out" code path; frames come out with alpha
            backdrop = None
        if backdrop is not None and self.person is not None:
            from PIL import ImageFilter
            bw, bh = backdrop.size
            sc = side / min(bw, bh)
            bd = backdrop.resize((max(side, int(bw * sc + 0.5)), max(side, int(bh * sc + 0.5))), Image.LANCZOS)
            l, t = (bd.width - side) // 2, (bd.height - side) // 2
            bd = bd.crop((l, t, l + side, t + side))
            bd = bd.filter(ImageFilter.GaussianBlur(float(acfg.get("backdrop_blur", 0.006)) * side))   # soft, like a phone portrait
            self.backdrop = np.asarray(bd).astype(np.float32)
            pm = self.person[..., None]
            self.img = self.img * pm + self.backdrop * (1 - pm)
        self.side = side
        self.P = pts - np.array([ox, oy])
        P = self.P
        # local face coordinates
        self.c0 = P[[33, 133, 263, 362]].mean(0)
        uv = self.uv(P[:, 0], P[:, 1])
        self.U, self.V = uv
        # lip line (between the lips) in face coordinates
        mu = (self.U[MID_UP] + self.U[MID_LO]) / 2
        mv = (self.V[MID_UP] + self.V[MID_LO]) / 2
        o = np.argsort(mu)
        self.line_u, self.line_v = mu[o], mv[o]
        self.mouth_c = (self.U[61] + self.U[291]) / 2
        self.mouth_hw = abs(self.U[291] - self.U[61]) / 2
        # working region around mouth / cheeks / brows
        idx = list(CHIN) + list(CHEEKS) + BROWS + UP_OUT + LO_OUT
        x1, y1 = P[idx].min(0) - fh * 0.18
        x2, y2 = P[idx].max(0) + fh * 0.18
        self.box = (max(0, int(x1)), max(0, int(y1)), min(side, int(x2)), min(side, int(y2)))
        bx1, by1, bx2, by2 = self.box
        ys, xs = np.mgrid[by1:by2, bx1:bx2].astype(np.float32)
        self.xs, self.ys = xs, ys
        self.pu, self.pv = self.uv(xs, ys)
        step = 4.0
        self.step = step
        gy, gx = np.mgrid[by1:by2 + step:step, bx1:bx2 + step:step].astype(np.float64)
        self.gfx = (xs - bx1) / step
        self.gfy = (ys - by1) / step
        sig = fh * float(acfg.get("softness", 0.09))
        corner_ids = list(CORNERS)
        shared = list(CHIN) + corner_ids + list(CHEEKS) + BROWS + ANCHORS
        self.low_ids = LO_IN + LO_OUT + shared      # lower half of the mouth + whole face
        self.up_ids = UP_IN + UP_OUT + shared       # upper half of the mouth + whole face
        self.f_low = _Field(P[self.low_ids], sig, gx, gy)
        self.f_up = _Field(P[self.up_ids], sig, gx, gy)
        self.eyes = [self._eye_prep(EYE_A_UP, EYE_A_LO), self._eye_prep(EYE_B_UP, EYE_B_LO)]
        if self.closed is not None:      # colour-match the closed-eye photo around each eye
            for e in self.eyes:
                x1, y1, x2, y2 = e["box"]
                ring = (e["pv"] < e["top"] - fh * 0.05) | (e["pv"] > e["bot"] + fh * 0.03)
                if ring.sum() > 20:
                    o_ = self.img[y1:y2, x1:x2][ring].mean(0)
                    c_ = self.closed[y1:y2, x1:x2][ring].mean(0)
                    e["cgain"] = (o_ / np.maximum(c_, 1.0)).astype(np.float32)
                else:
                    e["cgain"] = np.ones(3, np.float32)
        self.irises = []
        if len(P) >= 478:
            for up, lo, ci, ring_ids in ((EYE_A_UP, EYE_A_LO, 468, [469, 470, 471, 472]),
                                         (EYE_B_UP, EYE_B_LO, 473, [474, 475, 476, 477])):
                self.irises.append(self._iris_prep(up, lo, ci, ring_ids))
        self.pivot = tuple(P[152] + ev * fh * 0.35)
        self.open_frac = float(acfg.get("open_frac", 0.15))

    def uv(self, x, y):
        dx, dy = x - self.c0[0], y - self.c0[1]
        return dx * self.eu[0] + dy * self.eu[1], dx * self.ev[0] + dy * self.ev[1]

    def _iris_prep(self, up, lo, ci, ring_ids):
        P = self.P
        poly = P[up + lo[::-1]]
        x1, y1 = poly.min(0) - 3
        x2, y2 = poly.max(0) + 3
        box = (max(0, int(x1)), max(0, int(y1)), int(x2) + 1, int(y2) + 1)
        w, h = box[2] - box[0], box[3] - box[1]
        m = Image.new("L", (w * 4, h * 4), 0)
        ImageDraw.Draw(m).polygon([((x - box[0]) * 4, (y - box[1]) * 4) for x, y in poly], fill=255)
        m = np.asarray(m.resize((w, h), Image.LANCZOS)).astype(np.float32) / 255
        ys, xs = np.mgrid[box[1]:box[3], box[0]:box[2]].astype(np.float32)
        c = P[ci]
        r = float(np.mean(np.linalg.norm(P[ring_ids] - c, axis=1)))
        g = np.exp(-((xs - c[0]) ** 2 + (ys - c[1]) ** 2) / (2 * (1.9 * r) ** 2)).astype(np.float32)
        ew = float(np.linalg.norm(P[up[0]] - P[up[-1]]))
        return dict(box=box, mask=m[..., None], xs=xs, ys=ys, g=g, ew=ew)

    def _gaze(self, img, gx, gy):
        """Move the irises a little (look aside / keep eye contact while the head turns)."""
        for e in self.irises:
            x1, y1, x2, y2 = e["box"]
            dx, dy = gx * e["ew"], gy * e["ew"]
            src = _sample(img, e["xs"] - dx * e["g"], e["ys"] - dy * e["g"])
            reg = img[y1:y2, x1:x2]
            img[y1:y2, x1:x2] = reg * (1 - e["mask"]) + src * e["mask"]

    def _eye_prep(self, up, lo):
        P = self.P
        pts = P[up + lo]
        x1, y1 = pts.min(0) - self.fh * 0.06
        x2, y2 = pts.max(0) + self.fh * 0.06
        y1 -= self.fh * 0.14                           # room for the upper lid that slides down
        x1, y1 = max(0, x1), max(0, y1)
        box = (int(x1), int(y1), int(x2) + 1, int(y2) + 1)
        ys, xs = np.mgrid[box[1]:box[3], box[0]:box[2]].astype(np.float32)
        pu, pv = self.uv(xs, ys)
        uu, vu = self.U[up], self.V[up]
        ul, vl = self.U[lo], self.V[lo]
        o1, o2 = np.argsort(uu), np.argsort(ul)
        top = np.interp(pu, uu[o1], vu[o1])
        bot = np.interp(pu, ul[o2], vl[o2])
        umin, umax = uu.min(), uu.max()
        edge = np.clip(np.minimum(pu - umin, umax - pu) / (0.10 * (umax - umin)), 0, 1)
        # landmarks sit inside the lash line: cover a little more so no iris peeks through
        mid = np.clip(1 - ((pu - (umin + umax) / 2) / (0.5 * (umax - umin) + 1e-6)) ** 2, 0, 1)
        top = top - self.fh * 0.022 * mid
        bot = bot + self.fh * 0.028 * mid
        # lid colour: skin just under the lower lid
        sv = bot + self.fh * 0.05
        sx = self.c0[0] + pu * self.eu[0] + sv * self.ev[0]
        sy = self.c0[1] + pu * self.eu[1] + sv * self.ev[1]
        skin = _sample(self.img, sx, sy)
        k = max(1, int(self.fh * 0.02))
        skin = (np.roll(skin, k, 1) + skin + np.roll(skin, -k, 1)) / 3
        return dict(box=box, pu=pu, pv=pv, top=top, bot=bot, edge=edge, skin=skin)

    # ------------------------------------------------------------ one frame
    def frame(self, o, wid, smile, brow, blink, gx=0.0, gy=0.0, brow2=None, concern=0.0, cheek=0.0, base=None):
        """brow = eyebrow lift of side A (or both), brow2 = side B (faces are never perfectly symmetric),
        concern = inner brows up (soft, caring face), cheek = cheeks lift (warm, real smile),
        base = start image (e.g. with the AI lips already in it)."""
        img = (self.img if base is None else base).copy()
        brow2 = brow if brow2 is None else brow2
        eu, ev, fh = self.eu, self.ev, self.fh
        A = self.open_frac * fh * o
        Uup = 0.22 * A
        s = (self.U - self.mouth_c) / self.mouth_hw
        prof = np.clip(1 - s ** 2, 0, 1) ** 0.6

        def vec(a, b):   # a along eu, b along ev
            return a * eu + b * ev

        corner = {}
        for i, sgn in CORNERS.items():
            out = (0.08 * wid * self.mouth_hw) + 0.04 * fh * smile
            corner[i] = vec(sgn * out, -0.05 * fh * smile + 0.12 * A)
        cheek_amt = cheek
        cheek = {i: vec(0.0, -(0.04 * smile + 0.03 * cheek_amt) * fh * w) for i, w in CHEEKS.items()}

        def brow_vec(i):
            k = BROWS.index(i)
            b = brow if k < 10 else brow2
            sgn = -1.0 if k < 10 else 1.0           # towards the middle of the face
            inner = 1.0 if i in BROW_INNER else 0.0
            return vec(-sgn * 0.010 * fh * concern * inner, -0.04 * fh * b - 0.032 * fh * concern * inner)

        dl = []
        for i in self.low_ids:
            if i in corner:
                dl.append(corner[i])
            elif i in cheek:
                dl.append(cheek[i])
            elif i in LO_IN:
                dl.append(vec(0.06 * wid * s[i] * self.mouth_hw, A * prof[i]))
            elif i in LO_OUT:
                dl.append(vec(0.06 * wid * s[i] * self.mouth_hw, A * (0.25 + 0.7 * prof[i])))
            elif i in CHIN:
                dl.append(vec(0, A * CHIN[i]))
            elif i in BROWS:
                dl.append(brow_vec(i))
            else:
                dl.append(vec(0, 0))
        du = []
        for i in self.up_ids:
            if i in corner:
                du.append(corner[i])
            elif i in cheek:
                du.append(cheek[i])
            elif i in UP_IN:
                du.append(vec(0.06 * wid * s[i] * self.mouth_hw, -Uup * prof[i]))
            elif i in UP_OUT:
                du.append(vec(0.06 * wid * s[i] * self.mouth_hw, -0.7 * Uup * prof[i]))
            elif i in BROWS:
                du.append(brow_vec(i))
            elif i in CHIN:
                du.append(vec(0, A * CHIN[i]))
            else:
                du.append(vec(0, 0))

        if o > 0.01 or abs(smile) > 0.01 or brow > 0.01 or brow2 > 0.01 or abs(wid) > 0.01 or concern > 0.01 or cheek_amt > 0.01:
            self._warp(img, self.f_low.eval(dl), self.f_up.eval(du), A, Uup)
        if self.irises and (abs(gx) > 0.003 or abs(gy) > 0.003):
            self._gaze(img, gx, gy)
        if blink > 0.04:
            for e in self.eyes:
                self._blink(img, e, blink)
        return img

    def _warp(self, img, Dl, Du, A, Uup):
        bx1, by1, bx2, by2 = self.box
        dl = _sample(Dl, self.gfx, self.gfy)
        du = _sample(Du, self.gfx, self.gfy)
        xs, ys = self.xs, self.ys
        lx, ly = xs - dl[..., 0], ys - dl[..., 1]
        ux, uy = xs - du[..., 0], ys - du[..., 1]
        lu, lv = self.uv(lx, ly)
        uu, uv_ = self.uv(ux, uy)
        low_ok = lv >= np.interp(lu, self.line_u, self.line_v)
        up_ok = uv_ < np.interp(uu, self.line_u, self.line_v)
        p_below = self.pv >= np.interp(self.pu, self.line_u, self.line_v)
        use_low = np.where(p_below, low_ok, low_ok & ~up_ok)
        use_up = ~use_low & up_ok
        line_p = np.interp(self.pu, self.line_u, self.line_v)
        sabs = np.abs((self.pu - self.mouth_c) / self.mouth_hw)
        g = (np.clip((1.1 - sabs) / 0.25, 0, 1) *
             np.clip((0.3 * self.fh - np.abs(self.pv - line_p)) / (0.1 * self.fh), 0, 1))
        gap = ~use_low & ~use_up & (g > 0.5)
        use_low = use_low | (~use_up & ~gap & p_below)
        sx = np.where(use_low, lx, ux)
        sy = np.where(use_low, ly, uy)
        out = _sample(img, sx, sy)
        # away from the mouth: one smooth blended field (no seams)
        wl = np.clip(0.5 + (self.pv - line_p) / (0.12 * self.fh), 0, 1)[..., None]
        db = dl * wl + du * (1 - wl)
        outb = _sample(img, xs - db[..., 0], ys - db[..., 1])
        gg = g[..., None]
        out = out * gg + outb * (1 - gg)
        if gap.any():
            ev = self.ev
            aloc = dl[..., 0] * ev[0] + dl[..., 1] * ev[1]
            uloc = -(du[..., 0] * ev[0] + du[..., 1] * ev[1])
            line = np.interp(self.pu, self.line_u, self.line_v)
            depth = np.clip((self.pv - (line - uloc)) / np.maximum(aloc + uloc, 0.5), 0, 1)
            sm = np.abs((self.pu - self.mouth_c) / self.mouth_hw)
            inner = (np.array([30, 6, 12], np.float32) * (1 - depth[..., None])
                     + np.array([92, 26, 34], np.float32) * depth[..., None])
            inner *= (1 - 0.35 * np.clip(sm - 0.5, 0, 1))[..., None]          # darker corners
            tw = np.clip((aloc + uloc - 0.03 * self.fh) / (0.05 * self.fh), 0, 1)
            teeth = tw * (depth < 0.3) * np.clip((0.62 - sm) / 0.15, 0, 1)
            teeth = teeth * np.clip(1 - depth / 0.3, 0, 1) ** 0.4
            inner = inner * (1 - teeth[..., None] * 0.75) + np.array([222, 214, 206], np.float32) * teeth[..., None] * 0.75
            tongue = tw * np.clip((depth - 0.62) / 0.3, 0, 1) * np.clip((0.7 - sm) / 0.3, 0, 1) * 0.6
            inner = inner * (1 - tongue[..., None]) + np.array([165, 70, 80], np.float32) * tongue[..., None]
            m = gap.astype(np.float32)
            m = (m + np.roll(m, 1, 0) + np.roll(m, -1, 0) + np.roll(m, 1, 1) + np.roll(m, -1, 1)) / 5
            m = np.maximum(m, gap * 0.85)[..., None]
            out = out * (1 - m) + inner * m
        img[by1:by2, bx1:bx2] = out

    def _blink(self, img, e, b):
        if self.closed is not None:
            return self._blink_real(img, e, b)
        return self._blink_warp(img, e, b)

    def _blink_real(self, img, e, b):
        """Blink with his REAL closed eyelid (from the closed-eye photo): the lid with its lashes
        slides down from the crease to the lash line; eyebrows and skin around never move."""
        x1, y1, x2, y2 = e["box"]
        reg = img[y1:y2, x1:x2]
        top, bot, pv, pu = e["top"], e["bot"], e["pv"], e["pu"]
        b = float(min(1.0, max(0.0, b)))
        if b > 0.5:                                    # a real blink always shuts the eye completely
            b = min(1.0, 0.5 + (b - 0.5) / 0.75)
        fh = self.fh
        E = top + (bot - top) * b                      # where the lash line is now
        L = fh * 0.10                                  # upper-lid zone above the eye
        shift = bot - E                                # closed lid moved up by this much
        sv = np.where(pv <= E + 1.0, pv + shift, pv)
        sx = self.c0[0] + pu * self.eu[0] + sv * self.ev[0]
        sy = self.c0[1] + pu * self.eu[1] + sv * self.ev[1]
        lid = _sample(self.closed, sx, sy) * e["cgain"]
        soft = max(0.8, fh * 0.006)
        w_in = np.clip((E + soft - pv) / (2 * soft), 0, 1)                       # covered by the lid
        top_ramp = np.clip((pv - (top - L)) / (0.7 * L), 0, 1)                   # fade into the crease
        top_ramp = top_ramp * top_ramp * (3 - 2 * top_ramp)
        w = w_in * np.where(pv < top, top_ramp * min(1.0, 2.5 * b), 1.0)
        if b > 0.85:                                   # fully shut: the lower lid of the closed photo too
            lo = np.clip((bot + fh * 0.04 - pv) / (fh * 0.04), 0, 1) * (pv > E)
            w = np.maximum(w, lo * (b - 0.85) / 0.15)
        # soft at the eye corners (wider than the old warp so the corners close too)
        uu = e["pu"]
        w = w * np.clip(e["edge"] * 1.6, 0, 1)
        img[y1:y2, x1:x2] = reg * (1 - w[..., None]) + lid * w[..., None]

    def _blink_warp(self, img, e, b):
        """Real blink: the upper eyelid (skin + lashes) slides down over the eye."""
        x1, y1, x2, y2 = e["box"]
        reg = img[y1:y2, x1:x2]
        top, bot, pv, pu = e["top"], e["bot"], e["pv"], e["pu"]
        b = min(1.0, b)
        L = self.fh * 0.12                              # height of upper lid that moves
        E = top + (bot - top) * b                       # new lash line
        a0 = top - L
        span = np.maximum(E - a0, 1e-3)
        # pixels between a0 and E show the lid from a0..top stretched down
        sv = a0 + (pv - a0) * (L / span)
        sv = np.where(pv < a0, pv, sv)
        sx = self.c0[0] + pu * self.eu[0] + sv * self.ev[0]
        sy = self.c0[1] + pu * self.eu[1] + sv * self.ev[1]
        moved = _sample(self.img, sx, sy)
        inside = np.clip((E + 1.0 - pv) / 1.5, 0, 1) * (pv > a0 - 1)
        w = (inside * e["edge"])[..., None]
        # a touch of shade along the closed lash line
        lw = max(0.8, self.fh * 0.007)
        lash = np.exp(-((pv - E) / lw) ** 2) * (e["edge"] > 0.3) * max(0.0, b - 0.5) * 2 * 0.35
        out = reg * (1 - w) + moved * w
        out = out * (1 - lash[..., None]) + np.array([40, 26, 24], np.float32) * lash[..., None]
        img[y1:y2, x1:x2] = out


# ---------------------------------------------------------------- real AI lips (MuseTalk)
JAW68 = [127, 234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397,
         288, 361, 323, 454, 356]
LOWER_FACE = [132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361,
              425, 327, 2, 98, 205]


class _LipFix:
    """MuseTalk draws thinner, paler lips than her real photo, so the lips seemed to change size
    between talking (AI) and pauses (photo). This measures her REAL lips once (thickness of the upper
    and lower lip along the mouth + lip colour) and makes every AI frame's lips the same:
    lips are found by colour, each lip is stretched outward (the opening between the lips is kept)
    and the colour is matched. Plain numpy, works on the 256x256 AI face."""

    def __init__(self, ref256, pts256, strength=0.85, lower=0.35):
        self.ok = False
        self.strength = float(strength)
        self.lower = float(lower)
        L = np.asarray(pts256, np.float64)
        c1, c2 = L[61], L[291]
        self.cx0, self.cx1 = float(min(c1[0], c2[0])), float(max(c1[0], c2[0]))
        self.mw = self.cx1 - self.cx0
        if self.mw < 20:
            return
        top = float(L[[0] + UP_OUT, 1].min())
        bot = float(L[[17] + LO_OUT, 1].max())
        self.roi = (int(max(0, self.cx0 - 0.3 * self.mw)), int(max(0, top - 0.45 * self.mw)),
                    int(min(256, self.cx1 + 0.3 * self.mw)), int(min(256, bot + 0.5 * self.mw)))
        self.ymid = float((L[13, 1] + L[14, 1]) / 2)
        ref = np.asarray(ref256, np.float32)
        m, x0, y0 = self._mask(ref)
        # her real lip line (between the lips) from the face points
        mu = np.concatenate([[L[78, 0]], L[UP_IN, 0], [L[308, 0]]])
        mv = (np.concatenate([[L[78, 1]], L[UP_IN, 1], [L[308, 1]]]) + np.concatenate([[L[78, 1]], L[LO_IN, 1], [L[308, 1]]])) / 2
        o = np.argsort(mu)
        line = np.interp(np.arange(x0, x0 + m.shape[1]), mu[o], mv[o]) - y0
        prof = self._profile(m, line)
        if prof is None:
            return
        u, yt, yiu, yil, yb = prof
        self.u = u
        self.tu0 = np.maximum(0, yiu - yt)
        self.tl0 = np.maximum(0, yb - yil)
        lm = m > 0.5
        self.col0 = ref[y0:y0 + m.shape[0], x0:x0 + m.shape[1]][lm].mean(0) if lm.sum() > 30 else None
        self.ok = self.col0 is not None and self.tu0.max() > 2

    def _mask(self, a):
        x0, y0, x1, y1 = self.roi
        reg = a[y0:y1, x0:x1]
        r, g, b = reg[..., 0], reg[..., 1], reg[..., 2]
        R = (r - g) / (r + g + b + 1) * 3
        sk, lp = np.percentile(R, 30), np.percentile(R, 97)
        m = np.clip((R - (sk + 0.5 * (lp - sk))) / (0.2 * (lp - sk) + 1e-6), 0, 1)
        m *= (reg.mean(-1) > 60)                       # not the black hijab / dark mouth inside
        # only near the mouth: an ellipse around it
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        cx = (self.cx0 + self.cx1) / 2
        e = ((xx - cx) / (0.65 * self.mw)) ** 2 + ((yy - self.ymid) / (0.42 * self.mw)) ** 2
        m *= np.clip((1.15 - e) / 0.15, 0, 1)
        return m, x0, y0

    def _profile(self, m, line=None):
        """Per column: top of upper lip, inner edge of upper lip, inner edge of lower lip, bottom of lower lip."""
        H, W = m.shape
        lip = m > 0.5
        cols = np.where(lip.sum(0) >= 3)[0]
        if len(cols) < 10:
            return None
        xa, xb = cols.min(), cols.max()
        n = xb - xa + 1
        yt, yiu, yil, yb = (np.full(n, np.nan) for _ in range(4))
        for k, x in enumerate(range(xa, xb + 1)):
            ys = np.where(lip[:, x])[0]
            if len(ys) < 2:
                continue
            t, bt = ys[0], ys[-1]
            gap = np.where(~lip[t:bt + 1, x])[0]
            if len(gap) >= 2:                          # mouth open: the gap between the lips
                runs = np.split(gap, np.where(np.diff(gap) > 1)[0] + 1)
                gr = max(runs, key=len)
                a_, b_ = t + gr[0], t + gr[-1]
            else:                                      # closed: lip line
                if line is not None:
                    a_ = b_ = float(np.clip(line[x], t, bt))
                else:
                    a_ = b_ = (t + bt) / 2
            yt[k], yiu[k], yil[k], yb[k] = t, a_, b_, bt
        ok = ~np.isnan(yt)
        if ok.sum() < 8:
            return None
        xs = np.arange(n)
        u = (xs + 0.5) / n
        out = []
        for arr in (yt, yiu, yil, yb):      # lip edges are smooth curves: robust polynomial fit
            uu, vv = u[ok], arr[ok]
            keep = np.ones(len(uu), bool)
            for _ in range(3):
                c = np.polyfit(uu[keep], vv[keep], 4)
                res = np.abs(np.polyval(c, uu) - vv)
                keep = res <= max(1.5, np.percentile(res, 80))
            fit = np.polyval(np.polyfit(uu[keep], vv[keep], 4), u)
            lo_, hi_ = np.percentile(vv[keep], 2), np.percentile(vv[keep], 98)
            out.append(np.clip(fit, lo_ - 1.0, hi_ + 1.0))     # never beyond what was really measured
        # thickness never negative, inner edges in order
        out[0] = np.minimum(out[0], out[1])
        out[2] = np.maximum(out[2], out[1])
        out[3] = np.maximum(out[3], out[2])
        self._xa = xa
        return [u] + out

    def __call__(self, patch):
        if not self.ok:
            return patch
        a = np.asarray(patch, np.float32)
        m, x0, y0 = self._mask(a)
        prof = self._profile(m)
        if prof is None:
            return patch
        u, yt, yiu, yil, yb = prof
        xa = self._xa
        tu = np.maximum(0, yiu - yt)
        tl = np.maximum(0, yb - yil)
        s = self.strength
        # target = her real lip thickness (only ever thicker, at most ~1.8x the AI lip)
        sl = s * self.lower                                   # v2: lower lip only a little (it used to "hang")
        tu_t = tu + s * np.clip(np.interp(u, self.u, self.tu0) - tu, 0, 0.5 * tu + 1.5)
        tl_t = tl + sl * np.clip(np.interp(u, self.u, self.tl0) - tl, 0, 0.2 * tl + 1.0)
        seen = (m > 0.5).sum(0)[xa:xa + len(u)] >= 3              # columns where lips were really found
        seen = np.convolve(seen.astype(np.float32), np.ones(5) / 5, "same") > 0.99
        tu_t = np.where(seen, tu_t, tu)
        tl_t = np.where(seen, tl_t, tl)
        H, W = m.shape
        reg = a[y0:y0 + H, x0:x0 + W]
        sy = np.tile(np.arange(H, dtype=np.float32)[:, None], (1, W))
        ys = np.arange(H, dtype=np.float32)
        for k in range(len(u)):
            x = xa + k
            ytp, ybp = yiu[k] - tu_t[k], yil[k] + tl_t[k]
            mu_, ml_ = 2.0 * (yt[k] - ytp) + 5, 3.0 * (ybp - yb[k]) + 6
            kd = [ytp - mu_, ytp, yiu[k], yil[k] + 1e-3, ybp, ybp + ml_]
            ks = [ytp - mu_, yt[k], yiu[k], yil[k] + 1e-3, yb[k], ybp + ml_]
            if not all(np.diff(kd) > 0):
                continue
            col = np.interp(ys, kd, ks)
            sy[:, x] = np.where((ys > kd[0]) & (ys < kd[-1]), col, ys)
        # fade the change out at the mouth corners (no seams)
        d = sy - ys[:, None]
        w = np.zeros(W, np.float32)
        w[xa:xa + len(u)] = np.clip(np.minimum(u, 1 - u) / 0.22, 0, 1) ** 1.5
        w = np.convolve(np.pad(w, 3, mode="edge"), np.ones(7) / 7, "valid")
        d = d * w[None, :]
        d = np.apply_along_axis(lambda c: np.convolve(np.pad(c, 2, mode="edge"), np.ones(5) / 5, "valid"), 1, d)
        sx = np.tile(np.arange(W, dtype=np.float32)[None, :], (H, 1))
        out = _sample(reg, sx, ys[:, None] + d)
        # colour: AI lips are paler than hers -> move their colour to her real lip colour
        m2 = _sample(m, sx, ys[:, None] + d)
        lm = m2 > 0.5
        if lm.sum() > 30:
            delta = (self.col0 - out[lm].mean(0)) * 0.8 * s
            mm = m2[..., None]
            mm = (mm + np.roll(mm, 1, 0) + np.roll(mm, -1, 0) + np.roll(mm, 1, 1) + np.roll(mm, -1, 1)) / 5
            out = out + delta[None, None, :] * mm
        a = a.copy()
        a[y0:y0 + H, x0:x0 + W] = np.clip(out, 0, 255)
        return a


class _LipWidth:
    """MuseTalk draws her mouth NARROWER than in her real photo (about 75-80 % of the width), so the
    lips looked smaller while she talks. This measures her real mouth width once and the AI mouth
    width over ALL frames (median), then widens every AI frame with ONE fixed, smooth stretch
    around the mouth. No colour masks and no per-frame guessing: nothing can smear or flicker."""

    def __init__(self, ref256, pts256, patches, strength=1.0, max_scale=1.3, thick=1.0):
        self.ok = False
        L = np.asarray(pts256, np.float64)
        self.cx = float((L[61, 0] + L[291, 0]) / 2)
        self.mw = float(abs(L[291, 0] - L[61, 0]))
        self.ymid = float((L[13, 1] + L[14, 1]) / 2)
        if self.mw < 20:
            return
        w0 = self._width(np.asarray(ref256, np.float32))
        keys = sorted(patches)
        ws = [self._width(np.asarray(patches[k], np.float32)) for k in keys[::max(1, len(keys) // 300)]]
        ws = np.array([w for w in ws if w == w and w > 0.3 * self.mw])
        if w0 != w0 or len(ws) < 5:
            return
        self.ratio = float(w0 / np.median(ws))
        sc = float(np.clip(self.ratio, 1.0, max_scale)) ** float(strength)
        self.scale = sc
        if sc < 1.02 and thick <= 1.0:
            return
        H = W = 256
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        a, b = 0.62 * self.mw, 1.05 * self.mw
        dx = xx - self.cx
        ax = np.abs(dx)
        t = np.clip((ax - a) / (b - a), 0, 1)
        t = t * t * (3 - 2 * t)                                   # smooth step
        # inside the mouth: stretched by sc; outside: smoothly back to no change (always monotonic)
        src = np.where(ax <= a, ax / sc, (a / sc) * (1 - t) + ax * t)
        # vertical: full effect on the lips (and an open jaw), fading out above and below
        dy = (yy - self.ymid) / self.mw
        wy = np.clip((0.62 - np.abs(np.where(dy < 0, dy * 1.25, dy))) / 0.3, 0, 1)
        wy = wy * wy * (3 - 2 * wy)
        xs = self.cx + np.sign(dx) * src
        self.xs = (xx + wy * (xs - xx)).astype(np.float32)
        # fuller lips: a small fixed vertical stretch around the lip line (fades out like above)
        th = float(thick)
        wv = np.clip((0.42 - np.abs(np.where(dy < 0, dy * 1.4, dy))) / 0.22, 0, 1)
        wv = wv * wv * (3 - 2 * wv) * (1 - t)
        self.ys = (yy - wv * (yy - self.ymid) * (1 - 1 / th)).astype(np.float32) if th > 1.0 else yy
        self.ok = True

    def _width(self, a):
        ya, yb = int(self.ymid - 0.06 * self.mw), int(self.ymid + 0.10 * self.mw)
        xa, xb = int(max(0, self.cx - 0.75 * self.mw)), int(min(256, self.cx + 0.75 * self.mw))
        reg = a[ya:yb, xa:xb]
        r, g, b = reg[..., 0], reg[..., 1], reg[..., 2]
        R = ((r - g) / (r + g + b + 1)).max(0)
        R = np.convolve(R, np.ones(3) / 3, "same")
        sk = np.median(np.r_[R[:8], R[-8:]])
        pk = np.percentile(R, 95)
        on = np.where(R > sk + 0.3 * (pk - sk))[0]
        return float(on.max() - on.min()) if len(on) > 2 else float("nan")

    def __call__(self, patch):
        if not self.ok:
            return patch
        return _sample(np.asarray(patch, np.float32), self.xs, self.ys)


class _Chain:
    def __init__(self, *f):
        self.f = [x for x in f if x is not None]

    def __call__(self, p):
        for f in self.f:
            p = f(p)
        return p


class _LazyLips:
    """dict-like: frame index -> lower-face patch (float32, face-box size), made on demand."""

    def __init__(self, raw, idx_all, step, orig, mask, size, fix=None, lips=None, detail=0.0, fh=100.0):
        import bisect
        self.raw, self.size, self.step = raw, size, step
        self.fix = fix
        # detail restore: the AI face is soft (256 px VAE). His real skin/beard texture (fine detail of
        # the photo) is put back around the mouth; the moving lips themselves get a light sharpen.
        self.detail = None
        if detail > 0:
            o = np.asarray(orig, np.float32)
            r = max(1.0, fh * 0.012)
            self.hf = (o - _boxblur(o, r)).astype(np.float32)
            self.r = r
            lm = np.zeros(o.shape[:2], np.float32)
            if lips is not None and len(lips) > 2:
                mi = Image.new("L", (o.shape[1], o.shape[0]), 0)
                ImageDraw.Draw(mi).polygon([tuple(q) for q in lips], fill=255)
                lm = np.asarray(mi, np.float32) / 255
                lm = np.clip(_boxblur(lm, fh * 0.05) * 1.6, 0, 1)      # lips + a small margin (they move)
            self.lipm = lm[..., None]
            self.detail = float(detail)
        self.mw = mask[..., 0] > 0.5
        self.omean = orig[self.mw].mean(0) if self.mw.any() else None
        self.keys = set(idx_all)
        self.done = sorted(raw)
        self._bisect = bisect.bisect_left
        self._last = (None, None)

    def __contains__(self, i):
        return i in self.keys

    def _one(self, i):
        r = self.raw[i]
        if self.fix is not None:          # same lip size + colour as her real photo
            try:
                r = np.clip(self.fix(r), 0, 255).astype(np.uint8)
            except Exception:
                pass
        g = np.asarray(Image.fromarray(r).resize(self.size, Image.LANCZOS)).astype(np.float32)
        if self.omean is not None:
            g += (self.omean - g[self.mw].mean(0)) * 0.9
        if self.detail is not None:
            ghf = g - _boxblur(g, self.r)
            g = g + self.detail * (self.hf - ghf) * (1 - self.lipm) + 0.6 * ghf * self.lipm
            g = np.clip(g, 0, 255)
        return g

    def __getitem__(self, i):
        if self._last[0] == i:
            return self._last[1]
        if i in self.raw:
            g = self._one(i)
        else:   # skipped frame: soft blend of the two nearest AI frames
            j = self._bisect(self.done, i)
            a_, b_ = self.done[max(0, j - 1)], self.done[min(len(self.done) - 1, j)]
            if b_ - a_ > self.step * 2 or a_ == b_:      # gap between two speech parts: nearest frame
                g = self._one(a_ if i - a_ <= b_ - i else b_)
            else:
                u = (i - a_) / (b_ - a_)
                g = self._one(a_) * (1 - u) + self._one(b_) * u
        self._last = (i, g)
        return g


# ---------------------------------------------------------------- circle frame styles
RING_STYLES = ("white", "gold", "story", "orbit", "pulse", "emerald_gold", "coin", "rose_glass", "scallop", "twin")


class RingStyler:
    """Frame around the round talking photo. avatar.ring_style:
      white        - plain white ring (Zoya / Maryam)
      gold         - metallic gold ring with a soft shadow
      story        - Instagram-story colour ring that slowly turns, white gap inside
      orbit        - thin white ring + a glowing arc that circles around her (tech look)
      pulse        - coloured ring that softly glows while she speaks (voice light)
      emerald_gold - deep emerald ring between two thin gold lines (classic Islamic look)
      coin         - gold coin edge with fine ridges, slowly turning (money theme)
      rose_glass   - frosted glass halo with a thin rose-gold line
      scallop      - soft blush flower-like scalloped edge with a gold line
      twin         - two thin rings turning in opposite directions (champagne + teal)
    Colours: ring_rgb / accent_rgb. Output frames are bigger than `size` by `pad` on every side
    (room for glow/shadow); reel_maker centres them on the same spot."""

    def __init__(self, size, acfg):
        self.size = int(size)
        self.style = str(acfg.get("ring_style", "white")).lower()
        if self.style not in RING_STYLES:
            self.style = "white"
        self.ring = max(6, self.size // 28) if self.style == "white" else max(8, self.size // 22)
        if self.style in ("story", "coin", "scallop"):
            self.ring = max(10, self.size // 20)
        if self.style in ("rose_glass", "twin"):
            self.ring = max(12, self.size // 18)
        self.pad = 0 if self.style == "white" else int(self.size * 0.09)
        self.D = self.size - 2 * self.ring
        self.c1 = tuple(int(v) for v in acfg.get("ring_rgb", self._default_c1()))
        self.c2 = tuple(int(v) for v in acfg.get("accent_rgb", self._default_c2()))
        self.N = self.size + 2 * self.pad
        S = 2                                         # drawn at 2x, then reduced (smooth edges)
        self.S = S
        N2 = self.N * S
        yy, xx = np.mgrid[0:N2, 0:N2].astype(np.float32)
        c = (N2 - 1) / 2
        self.r = np.hypot(xx - c, yy - c) / S         # radius in output pixels
        self.ang = (np.arctan2(yy - c, xx - c) + np.pi) / (2 * np.pi)   # 0..1
        R = self.size / 2
        self.R = R
        self.anims = []
        self.static = self._build()
        if self.anim is not None:                  # older single-layer styles
            spd = 360 / (6.0 if self.style == "orbit" else 14.0)
            self.anims = [(self.anim[0], self.anim[1], spd)] + self.anims
        self.r = self.ang = None

    def _default_c1(self):
        return {"gold": (212, 175, 55), "story": (214, 41, 118), "orbit": (255, 255, 255),
                "pulse": (16, 185, 129), "emerald_gold": (6, 95, 70), "coin": (190, 150, 50),
                "rose_glass": (183, 110, 121), "scallop": (246, 214, 216), "twin": (231, 209, 160)}.get(self.style, (255, 255, 255))

    def _default_c2(self):
        return {"gold": (255, 236, 170), "story": (254, 218, 117), "orbit": (34, 211, 238),
                "pulse": (110, 231, 183), "emerald_gold": (224, 186, 92), "coin": (255, 232, 150),
                "rose_glass": (240, 190, 180), "scallop": (214, 175, 90), "twin": (45, 180, 170)}.get(self.style, (255, 255, 255))

    def _ringmask(self, r0, r1, soft=0.8):
        r = self.r
        return np.clip(np.minimum(r - r0, r1 - r) / soft + 0.5, 0, 1)

    def _img(self, rgb, a):
        out = np.concatenate([rgb, (a * 255)[..., None]], -1)
        im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGBA")
        return im.resize((self.N, self.N), Image.LANCZOS)

    def _glow(self, r_mid, width, strength):
        d = np.abs(self.r - r_mid)
        return np.exp(-(d / width) ** 2) * strength

    def _build(self):
        R, rg = self.R, self.ring
        st = self.style
        H = self.r.shape
        z = np.zeros(H + (3,), np.float32)
        c1, c2 = np.array(self.c1, np.float32), np.array(self.c2, np.float32)
        self.anim = None
        if st == "white":
            a = self._ringmask(-1, R)
            return self._img(z + 255, a)
        if st == "gold":
            # metallic: light/dark bands around the ring + shadow below
            t = 0.5 + 0.5 * np.cos((self.ang * 2 + 0.15) * 2 * np.pi)
            band = 0.5 + 0.5 * np.cos((self.r - (R - rg / 2)) / (rg / 2) * np.pi / 2)
            col = c1[None, None] * (1 - t[..., None]) + c2[None, None] * t[..., None]
            col = col * (0.75 + 0.25 * band[..., None])
            ringa = self._ringmask(R - rg, R)
            sh = self._glow(R + 2, self.pad * 0.55, 0.45) * (self.r > R - rg)
            rgb = col * ringa[..., None]
            a = np.maximum(ringa, sh)
            rgb = np.where(ringa[..., None] > 0, rgb / np.maximum(a, 1e-3)[..., None], 0)
            return self._img(rgb, a)
        if st == "emerald_gold":
            outer = self._ringmask(R - 3, R)
            inner = self._ringmask(R - rg, R - rg + 3)
            body = self._ringmask(R - rg + 3, R - 3)
            sh = self._glow(R + 2, self.pad * 0.5, 0.4) * (self.r > R - rg)
            rgb = c2 * np.maximum(outer, inner)[..., None] + c1 * body[..., None]
            ringa = np.clip(outer + inner + body, 0, 1)
            a = np.maximum(ringa, sh)
            rgb = np.where(ringa[..., None] > 0, rgb / np.maximum(ringa, 1e-3)[..., None], 0)
            return self._img(rgb, a)
        if st == "story":
            stops = np.array([(254, 218, 117), (250, 126, 30), (214, 41, 118), (150, 47, 191),
                              (79, 91, 213), (254, 218, 117)], np.float32)
            x = self.ang * (len(stops) - 1)
            i0 = np.clip(np.floor(x).astype(int), 0, len(stops) - 2)
            f = (x - i0)[..., None]
            col = stops[i0] * (1 - f) + stops[i0 + 1] * f
            gap = max(3, rg // 3)
            ringa = self._ringmask(R - rg + gap, R)
            white = self._ringmask(R - rg, R - rg + gap)
            col_img = self._img(col, ringa)                      # turns (animated)
            self.anim = ("rotate", col_img)
            return self._img(z + 255, white)
        if st == "orbit":
            # dark glass track + a bright arc with a glowing head that circles around her
            track = self._ringmask(R - rg, R)
            line = self._ringmask(R - rg, R - rg + 2)
            rgb = np.array([15, 23, 42], np.float32)[None, None] * (1 - line[..., None]) + 255 * line[..., None]
            a = np.maximum(track * 0.78, line)
            tail = np.clip(1 - self.ang / 0.42, 0, 1) ** 0.6 * (self.ang < 0.42)
            arc = self._ringmask(R - rg + 2, R) * tail
            glow = self._glow(R - rg / 2, rg * 1.3, 0.9) * tail * (self.r > R - rg)
            hd = (self.r - (R - rg / 2)) ** 2 + (np.minimum(self.ang, 1 - self.ang) * 2 * np.pi * R) ** 2
            head = np.exp(-hd / (rg * 0.75) ** 2)
            a2 = np.clip(np.maximum(np.maximum(arc * 1.2, glow), head), 0, 1)
            rgb2 = c2[None, None] * (1 - head[..., None]) + 255 * head[..., None]
            self.anim = ("rotate", self._img(rgb2, a2))
            return self._img(rgb, a)
        if st == "pulse":
            ringa = self._ringmask(R - rg, R)
            inner = self._ringmask(R - rg, R - rg + 2)
            rgb = c1[None, None] * (1 - inner[..., None]) + c2[None, None] * inner[..., None]
            glow = self._glow(R, self.pad * 0.6, 1.0) * (self.r > R - rg / 2)
            self.anim = ("pulse", self._img(z + c2, glow))
            return self._img(rgb, ringa)
        if st == "coin":
            ridge = 0.5 + 0.5 * np.cos(self.ang * 2 * np.pi * 120)
            band = 0.5 + 0.5 * np.cos((self.r - (R - rg / 2)) / (rg / 2) * np.pi / 2)
            t = 0.5 + 0.5 * np.cos((self.ang * 2 + 0.15) * 2 * np.pi)
            col = c1[None, None] * (1 - t[..., None]) + c2[None, None] * t[..., None]
            outer = self._ringmask(R - rg * 0.55, R)
            col = col * np.where(outer > 0.5, 0.72 + 0.28 * ridge, 0.85 + 0.15 * band)[..., None]
            ringa = self._ringmask(R - rg, R)
            line = self._ringmask(R - rg * 0.58, R - rg * 0.5)
            col = col * (1 - 0.35 * line[..., None])
            sh = self._glow(R + 2, self.pad * 0.55, 0.45) * (self.r > R - rg)
            self.anims = [("rotate", self._img(col, ringa), 360 / 24.0)]
            return self._img(z, sh)
        if st == "rose_glass":
            glass = self._ringmask(R - rg, R) * 0.42
            line = self._ringmask(R - rg, R - rg + 3)
            rim = self._ringmask(R - 1.5, R) * 0.8
            t = (0.5 + 0.5 * np.cos((self.ang + 0.1) * 2 * np.pi))[..., None]
            rose = c1[None, None] * (1 - t) + c2[None, None] * t
            rgb = np.where(line[..., None] > 0, rose, 255.0)
            a = np.clip(np.maximum(np.maximum(glass, line), rim), 0, 1)
            sh = self._glow(R + 3, self.pad * 0.6, 0.35) * (self.r > R - 2)
            a2 = np.maximum(a, sh)
            rgb = np.where(a[..., None] > 0.01, rgb, 0)
            return self._img(rgb, a2)
        if st == "scallop":
            n = 24
            edge = R - rg * 0.45 * (1 - np.abs(np.cos(np.pi * n * self.ang)) ** 0.6)
            body = np.clip(np.minimum(self.r - (R - rg), edge - self.r) / 0.8 + 0.5, 0, 1)
            line = self._ringmask(R - rg, R - rg + 2.5)
            rgb = c1[None, None] * (1 - line[..., None]) + c2[None, None] * line[..., None]
            sh = self._glow(R, self.pad * 0.5, 0.3) * (self.r > R - rg)
            ringa = np.clip(np.maximum(body, line), 0, 1)
            self.anims = [("rotate", self._img(rgb, ringa), 360 / 40.0)]
            return self._img(z, sh)
        if st == "twin":
            w = 3.5
            dash = (np.cos(self.ang * 2 * np.pi * 36) > -0.35).astype(np.float32)
            o_ring = self._ringmask(R - w, R) * dash
            i_ring = self._ringmask(R - rg, R - rg + w)
            dots = np.zeros_like(self.r)
            for k in range(3):
                da = np.minimum(np.abs(self.ang - k / 3), 1 - np.abs(self.ang - k / 3)) * 2 * np.pi * (R - rg + w / 2)
                dots = np.maximum(dots, np.exp(-((self.r - (R - rg + w / 2)) ** 2 + da ** 2) / 4.5 ** 2))
            gap = self._ringmask(R - rg + w, R - w) * 0.35
            sh = self._glow(R + 2, self.pad * 0.5, 0.35) * (self.r > R - rg)
            base_a = np.maximum(gap, sh)
            base_rgb = np.where(gap[..., None] > 0.01, np.array([20, 30, 40], np.float32), 0) + z
            ia = np.clip(np.maximum(i_ring, dots), 0, 1)
            self.anims = [("rotate", self._img(z + c1, o_ring), 360 / 30.0),
                          ("rotate", self._img(z + c2 * (1 - dots[..., None]) + 255 * dots[..., None], ia), -360 / 18.0)]
            return self._img(base_rgb, base_a)
        return self._img(z + 255, self._ringmask(-1, R))

    def frame(self, face, mask, i, loud=0.0, fps=30):
        """face: D x D image; mask: D x D circle mask. Returns the RGBA badge for frame i."""
        N, pad, rg = self.N, self.pad, self.ring
        out = Image.new("RGBA", (N, N), (0, 0, 0, 0))
        for kind, img, spd in self.anims:
            if kind == "pulse":
                lvl = float(np.clip(0.25 + 0.9 * loud, 0, 1))
                g = img.copy()
                g.putalpha(img.getchannel("A").point(lambda v: int(v * lvl)))
                out.alpha_composite(g)
        out.alpha_composite(self.static)
        for kind, img, spd in self.anims:
            if kind == "rotate":
                out.alpha_composite(img.rotate(-spd * i / fps, resample=Image.BICUBIC))
        out.paste(face, (pad + rg, pad + rg), mask)
        return out


def _ai_mouth(rig, track, sr, acfg, log=print):
    if os.environ.get("LIPTEST_CFG"):                    # test-only: override settings from env (JSON)
        import json as _j
        acfg = dict(acfg); acfg.update(_j.loads(os.environ["LIPTEST_CFG"]))
    """Run MuseTalk on the still face. Returns (patches[25fps], weights[25fps], box, mask) or None."""
    import time
    from PIL import ImageFilter
    import lipsync
    t0 = time.time()
    P, fh = rig.P, rig.fh
    x1, x2 = P[JAW68, 0].min(), P[JAW68, 0].max()
    ny, y2 = P[5, 1], P[152, 1]
    y1 = ny - (y2 - ny)
    y2 = y2 + 0.05 * fh
    box = [int(max(0, x1)), int(max(0, y1)), int(min(rig.side, x2)), int(min(rig.side, y2))]
    bw, bh = box[2] - box[0], box[3] - box[1]
    base = Image.fromarray(np.clip(rig.img, 0, 255).astype(np.uint8))
    crop = np.asarray(base.crop(box).resize((256, 256), Image.LANCZOS))
    # where to paste: lower face (nose down to chin), soft edges
    m = Image.new("L", (rig.side, rig.side), 0)
    ImageDraw.Draw(m).polygon([tuple(P[i]) for i in LOWER_FACE], fill=255)
    m = m.filter(ImageFilter.MinFilter(max(3, int(fh * 0.04) | 1)))
    m = m.filter(ImageFilter.GaussianBlur(fh * 0.04))
    mask = np.asarray(m.crop(box)).astype(np.float32)[..., None] / 255.0

    mt = lipsync.MuseTalk(log=log)
    chunks = mt.audio_chunks(track, sr, fps=25)
    T = chunks.shape[0]
    # only spend time on frames where she is speaking
    hop = sr / 25
    rms = np.array([float(np.sqrt(np.mean(track[int(i * hop):int((i + 1) * hop)] ** 2) + 1e-12)) for i in range(T)])
    voiced = rms > max(1e-3, np.percentile(rms, 95) * 0.06)
    on = np.zeros(T, bool)
    for i in np.where(voiced)[0]:
        on[max(0, i - 3):i + 4] = True
    w = on.astype(np.float32)
    w = np.convolve(np.pad(w, 2, mode="edge"), np.ones(5) / 5, "valid")      # fade in/out
    idx_all = [i for i in range(T) if w[i] > 0]
    # long Reels: the AI draws every 2nd frame, the frames in between are blended (half the time)
    step = max(1, int(acfg.get("ai_frame_step", 1)))
    fill = bool(acfg.get("ai_fill", True)) and step > 1
    idx = idx_all[::step]
    if idx_all and idx[-1] != idx_all[-1]:
        idx.append(idx_all[-1])
    # fill pass (after the main pass): the skipped frames get real AI lips too while time allows
    have = set(idx)
    extra = [i for i in idx_all if i not in have] if fill else []
    ref = mt.encode_ref(crop)
    batch = int(os.environ.get("MUSETALK_BATCH", acfg.get("ai_batch", 4)))
    budget = float(os.environ.get("AI_MAX_MINUTES", acfg.get("ai_max_minutes", 45))) * 60
    patches = {}
    t1 = time.time()
    cache_f = os.environ.get("MUSETALK_CACHE")          # testing only: reuse AI lips between test renders
    if cache_f and os.path.exists(cache_f):
        z = np.load(cache_f)
        patches = {int(k): z[k] for k in z.files}
        idx, extra, first = [], [], 0
        log(f"   [lipsync] {len(patches)} AI lip frames loaded from cache")
    for k in range(0, len(idx), batch):
        sel = idx[k:k + batch]
        outs = mt.generate(ref, chunks[sel], batch=len(sel), log=lambda *_: None)
        for i, o in zip(sel, outs):
            patches[i] = o
        done = k + len(sel)
        per = (time.time() - t1) / done
        if k == 0 or (k // batch) % 10 == 0:
            log(f"   [lipsync] {done}/{len(idx)} frames, {per:.1f}s per frame")
        if k == 0:
            t1, first = time.time(), done           # ignore warm-up of the first batch
        elif done - first >= 6:
            per = (time.time() - t1) / (done - first)
        if done - first >= 6 and per * (len(idx) - done) + (time.time() - t0) > budget:
            raise RuntimeError(f"too slow ({per:.1f}s per frame) - using the simple mouth instead")
    n_fill = 0
    if extra:
        t2 = time.time()
        fill_budget = budget * float(acfg.get("ai_fill_share", 0.8))     # keep a safety margin
        for k in range(0, len(extra), batch):
            per = (time.time() - t1) / max(1, len(patches) - first) if k == 0 else (time.time() - t2) / k
            if (time.time() - t0) + per * batch > fill_budget:
                log(f"   [lipsync] fill pass stopped by the time limit ({n_fill}/{len(extra)} in-between frames)")
                break
            sel = extra[k:k + batch]
            for i, o in zip(sel, mt.generate(ref, chunks[sel], batch=len(sel), log=lambda *_: None)):
                patches[i] = o
            n_fill += len(sel)
            if (k // batch) % 25 == 0:
                log(f"   [lipsync] fill pass {n_fill}/{len(extra)}")
        if n_fill == len(extra):
            log(f"   [lipsync] every frame has real AI lips ({len(patches)} frames)")
        idx = sorted(patches)
    if cache_f and not os.path.exists(cache_f):
        np.savez(cache_f, **{str(k): v for k, v in patches.items()})
    idx = sorted(patches) if cache_f else idx
    # small 256px faces are kept; each one is resized + colour matched only when its frame is drawn
    # (keeps memory low: a 60 s Reel has ~1100 lip frames)
    if os.environ.get("LIPTEST_DUMP"):                   # test-only: save the reference face for offline tests
        np.savez(os.environ["LIPTEST_DUMP"], crop=crop, P=P, box=np.array(box))
    fix = None
    if acfg.get("lip_match", True):
        try:
            L256 = (P - np.array(box[:2], np.float64)) * np.array([256.0 / bw, 256.0 / bh])
            fix = _LipFix(crop, L256, float(acfg.get("lip_match_strength", 0.85)),
                          float(acfg.get("lip_match_lower", 0.35)))
            log(f"   [lipsync] lip match: {'on' if fix.ok else 'off (lips not found)'}")
            fix = fix if fix.ok else None
        except Exception as e:
            log(f"   [lipsync] lip match skipped: {e}")
            fix = None
    if acfg.get("lip_width", False):          # v3: AI mouth as wide as her real mouth
        try:
            L256 = (P - np.array(box[:2], np.float64)) * np.array([256.0 / bw, 256.0 / bh])
            lw = _LipWidth(crop, L256, patches, float(acfg.get("lip_width_strength", 1.0)),
                           float(acfg.get("lip_width_max", 1.3)), float(acfg.get("lip_thick", 1.0)))
            if lw.ok:
                log(f"   [lipsync] mouth width: AI mouth widened x{lw.scale:.2f} (measured {lw.ratio:.2f})")
                fix = _Chain(lw, fix)
            else:
                log("   [lipsync] mouth width: no change needed")
        except Exception as e:
            log(f"   [lipsync] mouth width skipped: {e}")
    lips = (P[UP_OUT + LO_OUT[::-1]] - np.array(box[:2], np.float64)) if len(P) > 409 else None
    if lips is not None:   # outer lip outline in order: upper left->right, lower right->left
        lips = np.concatenate([P[[61] + UP_OUT + [291]], P[LO_OUT[::-1]]]) - np.array(box[:2], np.float64)
    out = _LazyLips(patches, idx_all, step, rig.img[box[1]:box[3], box[0]:box[2]], mask, (bw, bh), fix,
                    lips=lips, detail=float(acfg.get("ai_detail", 0.7)), fh=fh)
    del mt, chunks, ref              # free the AI models before the video is put together
    try:
        import gc, ctypes
        gc.collect()
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    log(f"   [lipsync] AI lips done: {len(idx)} AI frames ({len(idx_all)} with blends) in {(time.time() - t0) / 60:.1f} min")
    return out, w, box, mask

# ---------------------------------------------------------------- natural (non-robotic) motion curves
def _keys_curve(n, fps, rng, gap, value_fn):
    """Move-and-hold curve: random key poses at irregular times, eased in/out (like a real person:
    she moves, rests a moment, moves again). Never periodic."""
    times, vals, t = [0.0], [value_fn(0)], 0.0
    while t < n / fps + 2:
        t += rng.uniform(*gap)
        times.append(t)
        vals.append(value_fn(len(vals)))
    times, vals = np.array(times), np.array(vals, np.float64)
    tt = np.arange(n) / fps
    idx = np.clip(np.searchsorted(times, tt, side="right") - 1, 0, len(times) - 2)
    t0, t1 = times[idx], times[idx + 1]
    u = np.clip((tt - t0) / np.maximum(t1 - t0, 1e-6), 0, 1)
    # ease that leaves early and arrives slowly (human motion is asymmetric)
    u = 1 - (1 - u) ** 2.2
    u = u * u * (3 - 2 * u)
    return vals[idx] + (vals[idx + 1] - vals[idx]) * u


def _jitter(n, fps, rng, amp, period=0.9):
    """Very small organic micro-motion (low-passed noise)."""
    k = max(3, int(period * fps))
    x = rng_normal(rng, n + 2 * k)
    ker = np.hanning(2 * k + 1)
    ker /= ker.sum()
    y = np.convolve(x, ker, "same")[k:k + n]
    return y / (np.std(y) + 1e-9) * amp


def rng_normal(rng, n):
    return np.array([rng.gauss(0, 1) for _ in range(n)])


def _natural_blinks(n, fps, rng, talk):
    """Human blink timing: irregular gaps (mostly 2-6 s), sometimes a double blink,
    preferably at a pause in speech. Fast close (~70 ms), slower open (~150 ms)."""
    starts, amps = [], []
    t = rng.uniform(0.6, 1.6)
    while t * fps < n:
        i = int(t * fps)
        # snap to a nearby pause (end of a phrase) if there is one
        lo, hi = max(0, i - int(0.5 * fps)), min(n - 1, i + int(0.5 * fps))
        if hi > lo:
            seg = talk[lo:hi]
            j = int(np.argmin(seg))
            if seg[j] < 0.35:
                i = lo + j
        starts.append(i)
        amps.append(rng.uniform(0.92, 1.0))
        if rng.random() < 0.15:                         # double blink
            starts.append(i + int(rng.uniform(0.22, 0.32) * fps))
            amps.append(rng.uniform(0.8, 1.0))
        t = i / fps + max(1.3, rng.lognormvariate(math.log(3.2), 0.35))
    rise = max(1, round(0.07 * fps))
    fall = max(2, round(0.15 * fps))
    return _envelope(n, starts, rise, 1, fall, amps)


# ---------------------------------------------------------------- head movement
def _smooth(n):
    return n * n * (3 - 2 * n)


def _remap(img, sx, sy):
    """Bilinear sample img (H,W,3 float) at source coords sx, sy (numpy only)."""
    h, w = img.shape[:2]
    sx = np.clip(sx, 0, w - 1.001)
    sy = np.clip(sy, 0, h - 1.001)
    x0 = sx.astype(np.int32)
    y0 = sy.astype(np.int32)
    fx = (sx - x0)[..., None]
    fy = (sy - y0)[..., None]
    a = img[y0, x0]
    b = img[y0, x0 + 1]
    c = img[y0 + 1, x0]
    d = img[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def _boxblur(a, r):
    """Fast box blur (2D or 3D array) with radius r using cumulative sums."""
    r = max(1, int(r))
    out = a
    for ax in (0, 1):
        c = np.cumsum(np.pad(out, [(r + 1, r) if i == ax else (0, 0) for i in range(out.ndim)], mode="edge"), axis=ax)
        n = out.shape[ax]
        out = (np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=ax) - np.take(c, np.arange(0, n), axis=ax)) / (2 * r + 1)
    return out


def _clean_plate(img, person, fh):
    """The room without her: fill the person area from the surrounding background."""
    bgw = (person < 0.08).astype(np.float32)
    plate = img.copy()
    todo = person >= 0.08
    for r in (fh * 0.12, fh * 0.3, fh * 0.7, fh * 1.5, fh * 3.0):
        den = _boxblur(bgw, r)
        num = _boxblur(img * bgw[..., None], r)
        ok = todo & (den > 0.03)
        plate[ok] = (num[ok] / den[ok][:, None])
        todo &= ~ok
    if todo.any():
        plate[todo] = img[bgw > 0].mean(0) if bgw.any() else img.mean((0, 1))
    plate = _boxblur(plate, fh * 0.05) * (1 - bgw[..., None]) + img * bgw[..., None]
    return plate.astype(np.float32)


def _torso_motion(n, fps, rng, talk, an, yaw_c, breath, amt, out_h):
    """Whole upper body moves like a person talking (cut-out mode only):
    slow sway from the hips, weight shifts left/right every few seconds, a small lean in on
    stressed words, breathing rise, and the body follows the head's turns a little.
    Returns (angle_deg, dx_px, dy_px, scale) per frame."""
    px = out_h / 760.0
    ang = _keys_curve(n, fps, rng, (3.0, 7.0), lambda j: rng.gauss(0, 0.85))
    dx = _keys_curve(n, fps, rng, (2.5, 6.0), lambda j: rng.gauss(0, 7.0))
    t = np.arange(n) / fps
    # lean in a little on stressed words (forward = slightly bigger + lower), relax after
    lean = np.zeros(n)
    if an:
        for ac in an.get("accents", []):
            a_ = 0.022 if ac.get("strong") else 0.011
            k = (t - ac["t"] + 0.12) / 0.45                    # starts just before the word
            lean += a_ * np.where(k < 0, 0, np.where(k < 1, np.sin(np.clip(k, 0, 1) * np.pi / 2),
                                                  np.exp(-(k - 1) * 1.4)))
    lean = np.minimum(lean, 0.03)
    engaged = 0.006 * np.clip(talk, 0, 1)                      # a touch more upright/forward while talking
    sc = 1.0 + (lean + engaged)
    # body follows the head turn a little (shoulders rotate with the head)
    follow = np.asarray(yaw_c, np.float64)
    if follow.std() > 1e-6:
        follow = follow / (np.abs(follow).max() + 1e-6)
    dx = dx + 6.0 * follow
    ang = ang + 0.5 * follow
    b = np.asarray(breath, np.float64)
    b = (b - b.min()) / (b.max() - b.min() + 1e-9)
    dy = -1.6 * b + 1290.0 * (lean + engaged)   # in-breath lifts; leaning in = bigger AND a bit lower (head comes closer)
    return amt * ang, amt * dx * px, amt * dy * px, 1.0 + amt * (sc - 1.0)


def _move_torso(fr, ang, dx, dy, sc):
    """Rotate/shift/scale the RGBA cut-out around his hips (below the frame). Rows are added
    below first, so the bottom edge of the video is always covered by his body."""
    if abs(ang) < 1e-3 and abs(dx) < 0.05 and abs(dy) < 0.05 and abs(sc - 1) < 1e-4:
        return fr
    w, h = fr.size
    padb = int(h * 0.12)
    big = Image.new("RGBA", (w, h + padb))
    big.paste(fr, (0, 0))
    last = fr.crop((0, h - 1, w, h)).resize((w, padb))
    big.paste(last, (0, h))
    cx, cy = w / 2.0, h + h * 0.55                             # pivot: his hips, below the frame
    a = math.radians(ang)
    ca, sa = math.cos(a) / sc, math.sin(a) / sc
    # inverse map: input = pivot + R(-a)/sc * (out - pivot - shift)
    A, B = ca, sa
    D, E = -sa, ca
    C = cx - A * (cx + dx) - B * (cy + dy)
    F = cy - D * (cx + dx) - E * (cy + dy)
    out = big.transform(big.size, Image.AFFINE, (A, B, C, D, E, F), resample=Image.BICUBIC)
    return out.crop((0, 0, w, h))


class _Grade:
    """Makes the cut-out man sit IN the video: soft edges, light from the scene wraps around his
    outline, and his colours/brightness lean a little towards the background (night = darker, sunset = warmer)."""

    def __init__(self, rig, bg_rgb, strength=1.0):
        self.fh = rig.fh
        p = rig.person
        core = p > 0.9
        own = rig.img[core].mean(0) if core.any() else np.array([128, 128, 128], np.float32)
        self.bg = np.asarray(bg_rgb if bg_rgb is not None else own, np.float32)
        lum = lambda c: float(0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2])
        lb, lo = max(lum(self.bg), 1.0), max(lum(own), 1.0)
        s = float(strength)
        # brightness: a gentle step towards the scene (never fully dark, never brighter than he is)
        self.gain = float(np.clip((lb / lo) ** (0.15 * s), 0.84, 1.03))
        tint = self.bg / lb
        self.tint = (1 + (tint / tint.mean() - 1) * 0.16 * s).astype(np.float32)   # a hint of the scene's colour
        self.wrap = 0.35 * s

    def __call__(self, img, alpha):
        from PIL import Image as _I
        a = np.clip(alpha, 0, 1).astype(np.float32)
        a = _boxblur(a, max(1.0, self.fh * 0.006))                 # soft edge like a real lens
        out = img * self.gain * self.tint[None, None, :]
        # light wrap: near the outline a little background light spills onto him
        inner = _boxblur(a, self.fh * 0.06)
        edge = np.clip((1 - inner) * 2.2, 0, 1) * a
        out = out * (1 - self.wrap * edge[..., None]) + self.bg[None, None, :] * (self.wrap * edge[..., None])
        rgba = np.dstack([np.clip(out, 0, 255), a * 255]).astype(np.uint8)
        return _I.fromarray(rgba, "RGBA")


HEART_WORDS = ("god", "allah", "heart", "faith", "believe", "soul", "grateful", "thank", "quran", "pray",
               "creator", "mercy", "love", "humble", "sincere", "spirit", "trust")


def _gesture_plan(n, fps, rng, an, script, hands, v_end):
    """When his hands move (gesture research: the hand rises during the ~0.35 s before the stressed
    word = 'stroke' on the word, holds through the phrase with small beats on the next stressed
    words, then goes down after the phrase; not every phrase, rest in between).
    Returns per frame: gesture index (-1 = none), raise amount 0..1, beat 0..1."""
    gi = np.full(n, -1, np.int32)
    e = np.zeros(n)
    beat = np.zeros(n)
    if not hands or not an or not an.get("phrases"):
        return gi, e, beat
    t = np.arange(n) / fps
    acc = [a["t"] for a in an.get("accents", [])]
    names = [h["name"] for h in hands]
    heart = [i for i, nm in enumerate(names) if nm == "c"]
    talk_ids = [i for i, nm in enumerate(names) if nm != "c"] or list(range(len(hands)))
    last_end, last_g = 0.5, -1
    ph = an["phrases"]
    k = 0
    while k < len(ph):
        p = ph[k]
        in_q = any(sc.get("kind") == "question" and sc["t0"] - 0.3 <= p["t0"] <= sc["t0"] + sc.get("dur", 0)
                   for sc in (script or []))                        # the closing question: open, inviting hand
        if p["t1"] - p["t0"] < 0.8 or p["t0"] < last_end + rng.uniform(0.8, 1.8) or \
                (rng.random() > 0.75 and not in_q):
            k += 1
            continue
        # merge with the next phrase(s) when the pause is short (one idea = one gesture)
        k2 = k
        while k2 + 1 < len(ph) and ph[k2]["pause_after"] < 0.4 and ph[k2 + 1]["t1"] - p["t0"] < 4.2 and rng.random() < 0.6:
            k2 += 1
        a_in = [a for a in acc if p["t0"] <= a <= ph[k2]["t1"]]
        apex = a_in[0] if a_in else p["t0"] + 0.3
        rise = rng.uniform(0.32, 0.42)
        s0 = max(apex - rise, last_end + 0.3)
        hold_end = min(ph[k2]["t1"] + 0.12, s0 + rise + 4.0, v_end / fps - 0.2)
        if hold_end - (s0 + rise) < 0.6:
            k = k2 + 1
            continue
        fall = rng.uniform(0.45, 0.6)
        # which gesture: hand on the heart for faith / God / heart words, else explaining hands
        words = []        # the words around this moment (word position estimated from the time in that part)
        for sc in script or []:
            if sc.get("t0", 0) - 0.2 <= apex <= sc.get("t0", 0) + sc.get("dur", 0) + 0.2:
                ws = sc.get("text", "").lower().split()
                if ws:
                    c = int(np.clip((apex - sc["t0"]) / max(sc.get("dur", 1), 0.1), 0, 1) * len(ws))
                    words = ws[max(0, c - 2):c + 5]
        pool = talk_ids
        if heart and not in_q and any(w.strip(".,;:!?'\"") in HEART_WORDS for w in words) and rng.random() < 0.7:
            pool = heart
        cand = [g for g in pool if g != last_g] or pool
        g = rng.choice(cand)
        m = (t >= s0) & (t <= hold_end + fall)
        gi[m] = g
        u = np.clip((t - s0) / rise, 0, 1)
        up = 1 - (1 - u) ** 3                                       # fast start, soft landing on the word
        d = np.clip((t - hold_end) / fall, 0, 1)
        down = d * d * (3 - 2 * d)
        e = np.where(m, up * (1 - down), e)
        for a in a_in[1:]:                                           # beats on the following stressed words
            if a < hold_end - 0.15:
                x = (t - a + 0.08) / 0.32
                beat += np.where((x > 0) & (x < 1), np.sin(np.clip(x, 0, 1) * np.pi), 0) * rng.uniform(0.6, 1.0)
        last_end, last_g = hold_end + fall, g
        k = k2 + 1
    beat = np.clip(beat, 0, 1) * (gi >= 0) * e
    return gi, e, beat


def _place_hand(h, e, beat, drift, fh):
    """The hand layer moved for raise amount e (0 = down below the frame, 1 = in the photo's pose):
    the forearm turns about the elbow (below the frame) and slides up."""
    side = h["a"].shape[0]
    if e >= 0.999 and abs(beat) < 1e-3 and abs(drift) < 1e-3:
        return h["rgb"], h["a"]
    ex, ey = h["elbow"]
    sgn = 1.0 if h["hand_x"] < ex - 0.03 * side else (-1.0 if h["hand_x"] > ex + 0.03 * side
                                                       else (1.0 if h["hand_x"] < side / 2 else -1.0))
    ang = sgn * (16.0 * (1 - e) + 1.6 * beat) + drift            # +: hand goes out to its side and down
    dy = (1 - e) * (side - h["y0"]) * 0.95 + 0.035 * fh * beat
    r = math.radians(ang)
    c_, s_ = math.cos(r), math.sin(r)
    # inverse map (PIL): input = R^-1 * (out - elbow - (0, dy)) + elbow   (+ang = counter-clockwise on screen)
    coef = (c_, -s_, ex - c_ * ex + s_ * (ey + dy), s_, c_, ey - s_ * ex - c_ * (ey + dy))
    rgb = np.asarray(h["pil"][0].transform((side, side), Image.AFFINE, coef, resample=Image.BILINEAR)).astype(np.float32)
    a = np.asarray(h["pil"][1].transform((side, side), Image.AFFINE, coef, resample=Image.BILINEAR)).astype(np.float32).copy()
    a *= min(1.0, e / 0.2) ** 0.7                                     # no hard pop at the very start
    return rgb, a


class HeadMover:
    """Moves only the head (face + hijab top); shoulders and the room stay still.
    roll = side tilt, nod = up/down, yaw = small left/right turn (face centre moves more than the outline)."""

    def __init__(self, rig):
        side, fh = rig.side, rig.fh
        P = rig.P
        ys, xs = np.mgrid[0:side, 0:side].astype(np.float32)
        self.xs, self.ys = xs, ys
        eu, ev = rig.eu, rig.ev
        eye = P[[33, 133, 263, 362]].mean(0)
        hc = eye + ev * fh * 0.15                       # head centre (a bit below the eyes)
        du = (xs - hc[0]) * eu[0] + (ys - hc[1]) * eu[1]
        dv = (xs - hc[0]) * ev[0] + (ys - hc[1]) * ev[1]
        # whole head = face + the complete hijab around it (top of the head and both sides)
        rv = np.where(dv < 0, fh * 1.45, fh * 1.05)       # up to the top of the hijab / down to below the chin
        r = np.sqrt((du / (fh * 1.18)) ** 2 + (dv / rv) ** 2)
        self.w = _smooth(np.clip((1.38 - r) / 0.38, 0, 1)).astype(np.float32)
        fc = (P[1] + eye) / 2                           # face centre (nose bridge)
        du2 = (xs - fc[0]) * eu[0] + (ys - fc[1]) * eu[1]
        dv2 = (xs - fc[0]) * ev[0] + (ys - fc[1]) * ev[1]
        r2 = np.sqrt((du2 / (fh * 0.55)) ** 2 + (dv2 / (fh * 0.75)) ** 2)
        self.w_in = _smooth(np.clip((1.4 - r2) / 0.9, 0, 1)).astype(np.float32)        # inner face (for turns)
        self.pivot = np.array(rig.pivot, np.float32)    # neck
        self.person = rig.person
        self.backdrop = rig.backdrop
        self.cutout = getattr(rig, "cutout", False)
        if self.backdrop is not None:   # she is cut out: she moves, the backdrop photo stays perfectly still
            chin = P[152]
            below = (xs - chin[0]) * ev[0] + (ys - chin[1]) * ev[1]          # distance below the chin
            self.shoulders = (self.person * np.clip((below - fh * 0.05) / (fh * 0.45), 0, 1)).astype(np.float32)
        elif self.person is not None:
            # she moves fully; the room right next to her head stretches a little, the rest stays still
            near = np.clip(_boxblur(self.person, fh * 0.22) * 2.2, 0, 1)
            near = _boxblur(np.maximum(self.person, near), fh * 0.05)
            self.w = (self.w * np.clip(near, 0, 1)).astype(np.float32)
        self.eu, self.ev, self.fh = eu.astype(np.float32), ev.astype(np.float32), fh

    def apply(self, img, roll_deg, nod, yaw, body=(0.0, 0.0), breath=0.0):
        a = math.radians(roll_deg)
        ca, sa = math.cos(a), math.sin(a)
        px, py = self.xs - self.pivot[0], self.ys - self.pivot[1]
        rx = ca * px - sa * py + self.pivot[0] - self.xs   # forward displacement of a rotation
        ry = sa * px + ca * py + self.pivot[1] - self.ys
        nx, ny = self.ev[0] * nod * self.fh, self.ev[1] * nod * self.fh
        yx, yy = self.eu[0] * yaw * self.fh, self.eu[1] * yaw * self.fh
        # the whole head (hijab included) turns; the face moves only a little extra (3D feel)
        dx = self.w * (rx + nx + 0.85 * yx) + self.w_in * 0.25 * yx
        dy = self.w * (ry + ny + 0.85 * yy) + self.w_in * 0.25 * yy
        if self.backdrop is not None:                   # she is cut out: her whole body can shift / breathe
            dx = dx + self.person * body[0] * self.fh
            dy = dy + self.person * body[1] * self.fh - self.shoulders * breath * self.fh
        sx, sy = self.xs - dx, self.ys - dy
        moved = _remap(img, sx, sy)
        if self.backdrop is None:
            return moved
        pm = _remap(self.person[..., None], sx, sy)
        if self.cutout:
            return moved, pm[..., 0]
        return moved * pm + self.backdrop * (1 - pm)


# ---------------------------------------------------------------- main entry
def render_frames(track, sr, acfg, out_dir, n_frames, fps=30, seed=None, face=None, script=None):
    """Write out_dir/f00000.png ... (round talking badge, RGBA). Returns the ffmpeg frame pattern.
    script = [dict(kind, t0, dur, text)] = what she says when (for meaning-based expressions)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    face = face or pick_photo(load_faces(acfg), acfg)
    if face is None:
        raise RuntimeError(f"{acfg.get('faces_file') or 'avatar_faces.json'} missing")
    print(f"   [avatar] photo: {face['file']}")
    cut = acfg.get("badge", "circle") == "cutout"
    rig = FaceRig(face, acfg, backdrop=None if cut else
                  pick_backdrop(acfg, random.Random(seed if seed is not None else random.random())))
    cut = cut and rig.person is not None
    if cut:
        out_h = int(acfg.get("cutout_height", 780))
        grade = _Grade(rig, acfg.get("_bg_rgb"), float(acfg.get("blend_strength", 1.0)))
        print(f"   [avatar] no circle: cut out over the video ({out_h}px tall)")

    # this Reel's "mood"
    mood = dict(smile_end=rng.uniform(0.45, 1.0), smile_talk=rng.uniform(0.0, 0.25),
                brow_rate=rng.uniform(0.35, 0.85), motion=rng.uniform(0.7, 1.2),
                gain=rng.uniform(0.95, 1.1))
    mood["motion"] *= float(acfg.get("head_motion", 1.0))

    n_voice = min(n_frames, int(len(track) / sr * fps) + 1)
    open_, wid, loud, slow = (np.zeros(n_frames) for _ in range(4))
    if n_voice > 1:
        fo, fw, fl, fs = _features(track, sr, fps, n_voice)
        open_[:n_voice], wid[:n_voice], loud[:n_voice], slow[:n_voice] = fo, fw, fl, fs
    open_ = np.clip(open_ * mood["gain"], 0, 1.1)
    # voice end = last loud frame
    loud_idx = np.where(loud > 0.1)[0]
    v_end = int(loud_idx[-1]) if len(loud_idx) else 0
    t = np.arange(n_frames)
    smile = np.where(t <= v_end, mood["smile_talk"],
                     mood["smile_talk"] + (mood["smile_end"] - mood["smile_talk"]) * np.clip((t - v_end) / (0.6 * fps), 0, 1))
    smile = smile * np.clip(t / (0.5 * fps), 0, 1) ** 0.5
    # eyebrows lift on stressed words
    starts, amps, last = [], [], -999
    for i in range(1, n_voice):
        if loud[i] - slow[i] > 0.38 and i - last > 0.9 * fps and rng.random() < mood["brow_rate"]:
            starts.append(i)
            amps.append(rng.uniform(0.5, 1.0))
            last = i
    brow = _envelope(n_frames, starts, 4, 7, 9, amps)
    # blinks: natural timing (see _natural_blinks)
    talk = np.convolve(np.pad((loud > 0.1).astype(np.float32), 12, mode="edge"), np.ones(25) / 25, "valid")[:n_frames]
    blink = _natural_blinks(n_frames, fps, rng, talk)

    size = int(acfg.get("size", 340))
    styler = RingStyler(size, acfg) if str(acfg.get("ring_style", "white")).lower() != "white" else None
    ring = styler.ring if styler else max(6, size // 28)
    loud_s = np.convolve(np.pad(np.asarray(loud, np.float32), 4, mode="edge"), np.ones(9) / 9, "valid")[:n_frames]
    D = size - 2 * ring
    mask = Image.new("L", (D * 2, D * 2), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, D * 2 - 1, D * 2 - 1), fill=255)
    mask = mask.resize((D, D), Image.LANCZOS)
    ring_img = Image.new("RGBA", (size * 2, size * 2), (0, 0, 0, 0))
    ImageDraw.Draw(ring_img).ellipse((0, 0, size * 2 - 1, size * 2 - 1), fill=(255, 255, 255, 255))
    ring_img = ring_img.resize((size, size), Image.LANCZOS)

    ai = None
    if acfg.get("engine", "simple") == "musetalk":
        try:
            import lipsync
            if not lipsync.available():
                raise RuntimeError("torch/diffusers not installed")
            ai = _ai_mouth(rig, track, sr, acfg)
        except Exception as e:
            print(f"   [lipsync] AI lips not used: {e}")
            ai = None
    if ai:   # real lips come from the AI; the simple mouth stays closed, smile only at the end
        open_[:] = 0
        wid[:] = 0
        smile = np.where(t <= v_end, 0.0, smile)

    mo = mood["motion"]
    hm = float(acfg.get("head_move", 1.0)) * mo
    turn = float(acfg.get("head_turn", 1.0))
    mover = HeadMover(rig) if hm > 0 else None
    k = rig.fh / 200.0      # motion scaled to face size
    life = 0.55 + 0.45 * talk                          # calmer in pauses, livelier while talking

    # nods: a small down-and-back on stressed words (not every word, varied size)
    nod_st, nod_amp, last = [], [], -999
    for i in range(1, n_voice):
        if loud[i] - slow[i] > 0.25 and i - last > rng.uniform(0.45, 0.9) * fps and rng.random() < 0.8:
            nod_st.append(i)
            nod_amp.append(rng.uniform(0.5, 1.0))
            last = i
    nod_env = _envelope(n_frames, nod_st, 4, 2, 9, nod_amp)
    tilt = rng.choice([-1.0, 1.0])                     # her habit: tilts to one side on emphasis

    # head turns: right / left / right / left, with irregular timing and size, eased (no robotic rhythm)
    side = [rng.choice([-1.0, 1.0])]
    def yaw_key(j):
        if j == 0:
            return 0.0
        side[0] = -side[0] if rng.random() < 0.85 else side[0]
        return side[0] * rng.uniform(0.035, 0.11)
    yaw_c = _keys_curve(n_frames, fps, rng, (0.9, 2.1), yaw_key) * turn
    roll_c = _keys_curve(n_frames, fps, rng, (1.2, 2.6), lambda j: rng.gauss(0, 1.3))
    pitch_c = _keys_curve(n_frames, fps, rng, (1.4, 3.0), lambda j: rng.gauss(0, 0.007))
    # posture: now and then she settles / shifts her body a little
    body_x = _keys_curve(n_frames, fps, rng, (2.5, 5.0), lambda j: rng.gauss(0, 0.010))
    body_y = _keys_curve(n_frames, fps, rng, (2.5, 5.0), lambda j: rng.gauss(0, 0.005))
    bper = rng.uniform(3.6, 4.8)
    breath = 0.006 * (0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(n_frames) / fps) / bper + rng.uniform(0, 6.28)))
    # eyes: mostly eye contact, short glances aside, and they stay on the camera while the head turns
    def gaze_key(j):
        if j > 0 and rng.random() < 0.22:
            return rng.choice([-1, 1]) * rng.uniform(0.06, 0.11)      # short glance aside
        return rng.gauss(0, 0.015)                                  # eye contact
    gaze_x = _keys_curve(n_frames, fps, rng, (0.7, 2.2), gaze_key)
    gaze_y = _keys_curve(n_frames, fps, rng, (0.7, 2.2), lambda j: rng.gauss(0, 0.012))
    jit = [_jitter(n_frames, fps, rng, a) for a in (0.25, 0.004, 0.0025)]
    cam = [_keys_curve(n_frames, fps, rng, (1.5, 3.5), lambda j: rng.gauss(0, 1.0)) for _ in range(3)]

    # ---- v9 "human" motion: driven by her voice pitch, pauses and words (see speech_motion.py)
    hum = None
    brow2 = brow
    concern = cheek = np.zeros(n_frames)
    yaw_g = np.zeros(n_frames)
    if acfg.get("human_motion", True) and n_voice > 1:
        try:
            import speech_motion
            an = speech_motion.analyze(track[:int(n_frames / fps * sr)], sr)
            hum = speech_motion.plan(an, n_frames, fps, rng, script, mood)
            print(f"   [avatar] human motion: {len(an['phrases'])} phrases, {len(an['accents'])} stressed words")
        except Exception as e:
            print(f"   [avatar] human motion not used: {e}")
            hum = None
    if hum is not None:
        brow, brow2 = hum["brow_l"], hum["brow_r"]
        concern, cheek = hum["concern"], hum["cheek"]
        blink = hum["blink"]
        nod_env = np.zeros(n_frames)                     # nods now come from the stressed words
        yaw_c = 0.55 * yaw_c + hum["yaw"] * turn         # head still turns right <-> left, now at phrase starts
        yaw_g = hum["yaw_g"]                             # head follows a glance (eyes lead ~70 ms)
        roll_c = 0.6 * roll_c
        pitch_c = 0.6 * pitch_c
        gaze_x, gaze_y = hum["gx"], hum["gy"]
        breath = hum["breath"]
        if ai:   # small warm smile while talking (only a hint, never over the AI lips' shape)
            smile = np.where(t <= v_end, 0.6 * hum["smile_add"] * (0.5 + mood["smile_end"]), smile)
        else:
            smile = smile + 0.6 * hum["smile_add"] * (t <= v_end)

    if cut:
        torso = _torso_motion(n_frames, fps, rng, talk, locals().get("an"), yaw_c, breath,
                              float(acfg.get("body_move", 1.0)) * mo, out_h)
    gest = None
    if rig.hands and hum is not None:
        an_ = locals().get("an")
        g_i, g_e, g_b = _gesture_plan(n_frames, fps, rng, an_, script, rig.hands, v_end)
        g_d = _keys_curve(n_frames, fps, rng, (1.2, 2.8), lambda j: rng.gauss(0, 0.9))   # hand never frozen
        gest = (g_i, g_e, g_b, g_d)
        print(f"   [avatar] hands: {len(rig.hands)} gestures, moving {100 * float((g_i >= 0).mean()):.0f}% of the time")
    prev = None
    for i in range(n_frames):
        yaw = hm * (float(yaw_c[i]) * (0.75 + 0.25 * float(life[i])) + float(jit[2][i]))
        # keep eye contact while the head turns (eyes counter-move), plus glances
        ew = rig.irises[0]["ew"] if rig.irises else 1.0
        gx = float(gaze_x[i]) - 0.33 * 1.1 * yaw * rig.fh / max(ew, 1.0) if rig.irises else 0.0
        gy = float(gaze_y[i]) + 0.015 * float(nod_env[i])
        yaw = yaw + hm * float(yaw_g[i])                # head following the eyes (no eye counter-move)
        base, aj = None, None
        if ai:   # AI lips go in first, then brows / cheeks / smile are shaped on top
            patches, wts, box, amask = ai
            j = min(int(i * 25 / fps + 0.5), len(wts) - 1)
            if j in patches and wts[j] > 0:
                aj = (j, round(float(wts[j]), 3))
                base = rig.img.copy()
                reg = base[box[1]:box[3], box[0]:box[2]]
                a_ = amask * float(wts[j])
                base[box[1]:box[3], box[0]:box[2]] = reg * (1 - a_) + patches[j] * a_
        key = (round(float(open_[i]), 3), round(float(wid[i]), 2), round(float(smile[i]), 3),
               round(float(brow[i]), 3), round(float(brow2[i]), 3), round(float(concern[i]), 3),
               round(float(cheek[i]), 3), round(float(blink[i]), 2), round(gx, 3), round(gy, 3), aj)
        img = prev[1] if prev and prev[0] == key else rig.frame(float(open_[i]), float(wid[i]),
                                                               float(smile[i]), float(brow[i]), float(blink[i]),
                                                               gx, gy, brow2=float(brow2[i]),
                                                               concern=float(concern[i]),
                                                               cheek=float(cheek[i]), base=base)
        prev = (key, img)
        alpha = rig.person if cut else None
        if mover is not None:
            roll = hm * (float(roll_c[i]) * float(life[i]) + float(jit[0][i]) + 0.45 * float(nod_env[i]) * tilt)
            nod = hm * (0.022 * float(nod_env[i]) + float(pitch_c[i]) + float(jit[1][i]) - 0.004 * float(talk[i]))
            if hum is not None:
                nod += hm * float(hum["nod"][i]) - 0.35 * float(breath[i])   # in-breath lifts the head a little
                roll += hm * float(hum["roll"][i])
            img = mover.apply(np.asarray(img, np.float32), roll, nod, yaw,
                              body=(hm * float(body_x[i]), hm * float(body_y[i])), breath=float(breath[i]))
            if cut:
                img, alpha = img
                alpha = alpha.copy()
                alpha[-6:] = np.maximum(alpha[-6:], alpha[-7])   # body sway never opens a gap at the bottom edge
        if gest is not None and gest[0][i] >= 0 and gest[1][i] > 0.002:
            hrgb, ha = _place_hand(rig.hands[int(gest[0][i])], float(gest[1][i]), float(gest[2][i]),
                                   float(gest[3][i]) * float(gest[1][i]), rig.fh)
            img = np.asarray(img, np.float32)
            img = img * (1 - ha[..., None]) + hrgb * ha[..., None]
            if cut and alpha is not None:
                alpha = np.maximum(alpha, ha)
        if cut:   # no circle: RGBA frame, colour-matched to the video, bottom edge = bottom of the video
            fr = grade(np.asarray(img, np.float32), alpha)
            fr = fr.resize((int(out_h * fr.width / fr.height + 0.5) & ~1, out_h), Image.LANCZOS)
            fr = _move_torso(fr, *[float(c[i]) for c in torso])
            fr.save(out_dir / f"f{i:05d}.png", compress_level=1)
            continue
        mo_cam = mo * float(acfg.get("camera_sway", 0.35))
        ang = mo_cam * 0.8 * float(cam[0][i])
        dx = mo_cam * k * 2.5 * float(cam[1][i])
        dy = mo_cam * k * 1.8 * float(cam[2][i])
        sc = 1 + 0.004 * float(cam[0][i]) * mo_cam
        if hum is not None:
            sc *= 1 + 0.014 * hm * float(hum["lean"][i])       # leans in slightly on the key word
        fr = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        fr = fr.rotate(ang, resample=Image.BICUBIC, center=rig.pivot, translate=(dx, dy))
        v = rig.vis / sc
        c0 = (rig.side - v) / 2
        facei = fr.resize((D, D), Image.LANCZOS, box=(c0, c0, c0 + v, c0 + v))
        if styler is not None:
            badge = styler.frame(facei, mask, i, float(loud_s[i]) if i < len(loud_s) else 0.0, fps)
        else:
            badge = ring_img.copy()
            badge.paste(facei, (ring, ring), mask)
        badge.save(out_dir / f"f{i:05d}.png", compress_level=1)
    return str(out_dir / "f%05d.png")
