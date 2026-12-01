"""
Generate a synthetic skin-disease IMAGE dataset for the CNN mini project.

Since real clinical skin-disease photos aren't available in this environment,
this script procedurally draws plausible-looking patches for 5 classes with
genuinely distinct visual patterns (color, texture, shape) so a CNN has real
signal to learn from. Every image is randomized (position, color jitter,
noise) so no two images in a class are identical.

Classes:
  Eczema              - mottled pink/red patches with fine dry speckling
  Psoriasis           - well-defined red plaques topped with silvery-white scale
  Fungal_Infection    - ring-shaped (annular) reddish lesion with a clear center
  Contact_Dermatitis  - diffuse, irregular blotchy redness/swelling
  Acne                - skin-tone background with clusters of small dark/red spots

Output layout:
  skin_image_dataset/
      Eczema/ img_0000.png ...
      Psoriasis/ ...
      Fungal_Infection/ ...
      Contact_Dermatitis/ ...
      Acne/ ...
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

np.random.seed(42)

IMG_SIZE = 96
IMAGES_PER_CLASS = 70
OUT_DIR = "skin_image_dataset"

CLASSES = ["Eczema", "Psoriasis", "Fungal_Infection", "Contact_Dermatitis", "Acne"]

SKIN_TONES = [(241, 194, 165), (224, 172, 135), (198, 134, 94),
              (161, 102, 67), (120, 73, 47)]


def base_skin(size):
    """A skin-toned background with soft natural noise."""
    tone = np.array(SKIN_TONES[np.random.randint(len(SKIN_TONES))], dtype=np.float32)
    arr = np.ones((size, size, 3), dtype=np.float32) * tone
    noise = np.random.normal(0, 6, (size, size, 3))
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, "RGB")
    return img.filter(ImageFilter.GaussianBlur(radius=1))


def jitter(color, amt=15):
    return tuple(int(np.clip(c + np.random.randint(-amt, amt), 0, 255)) for c in color)


def gen_eczema(size):
    img = base_skin(size)
    draw = ImageDraw.Draw(img)
    n_patches = np.random.randint(4, 8)
    for _ in range(n_patches):
        cx, cy = np.random.randint(size*0.2, size*0.8, 2)
        r = np.random.randint(int(size*0.08), int(size*0.18))
        color = jitter((205, 92, 92), 20)
        draw.ellipse([cx-r, cy-r, cx+r, cy+r], fill=color)
    # fine dry speckling
    arr = np.array(img)
    speck_mask = np.random.rand(size, size) < 0.04
    arr[speck_mask] = [235, 225, 220]
    img = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(radius=0.6))
    return img


def gen_psoriasis(size):
    img = base_skin(size)
    draw = ImageDraw.Draw(img)
    n_patches = np.random.randint(2, 4)
    for _ in range(n_patches):
        cx, cy = np.random.randint(size*0.25, size*0.75, 2)
        rw = np.random.randint(int(size*0.15), int(size*0.28))
        rh = np.random.randint(int(size*0.12), int(size*0.22))
        # well-defined red plaque
        draw.ellipse([cx-rw, cy-rh, cx+rw, cy+rh], fill=jitter((178, 34, 34), 15))
        # silvery-white scale on top (slightly smaller, blotchy)
        for _ in range(12):
            sx = cx + np.random.randint(-rw+4, rw-4)
            sy = cy + np.random.randint(-rh+4, rh-4)
            sr = np.random.randint(3, 7)
            draw.ellipse([sx-sr, sy-sr, sx+sr, sy+sr], fill=jitter((230, 230, 225), 10))
    return img.filter(ImageFilter.GaussianBlur(radius=0.4))


def gen_fungal(size):
    img = base_skin(size)
    draw = ImageDraw.Draw(img)
    n_rings = np.random.randint(1, 3)
    for _ in range(n_rings):
        cx, cy = np.random.randint(size*0.3, size*0.7, 2)
        r_outer = np.random.randint(int(size*0.18), int(size*0.3))
        ring_width = np.random.randint(4, 8)
        color = jitter((190, 70, 70), 15)
        draw.ellipse([cx-r_outer, cy-r_outer, cx+r_outer, cy+r_outer], outline=color, width=ring_width)
        # slightly raised inner ring edge
        r_inner = r_outer - ring_width - 2
        if r_inner > 4:
            draw.ellipse([cx-r_inner, cy-r_inner, cx+r_inner, cy+r_inner], outline=jitter((210, 120, 110), 10), width=2)
    return img.filter(ImageFilter.GaussianBlur(radius=0.5))


def gen_contact_dermatitis(size):
    img = base_skin(size)
    draw = ImageDraw.Draw(img)
    n_blotches = np.random.randint(5, 10)
    for _ in range(n_blotches):
        cx, cy = np.random.randint(size*0.15, size*0.85, 2)
        rw = np.random.randint(int(size*0.08), int(size*0.2))
        rh = np.random.randint(int(size*0.08), int(size*0.2))
        color = jitter((220, 100, 100), 25)
        draw.ellipse([cx-rw, cy-rh, cx+rw, cy+rh], fill=color)
    return img.filter(ImageFilter.GaussianBlur(radius=2.2))  # diffuse/blurry edges


def gen_acne(size):
    img = base_skin(size)
    draw = ImageDraw.Draw(img)
    n_spots = np.random.randint(10, 22)
    for _ in range(n_spots):
        cx, cy = np.random.randint(size*0.1, size*0.9, 2)
        r = np.random.randint(2, 5)
        color = jitter((150, 40, 40), 25) if np.random.rand() > 0.3 else jitter((90, 60, 50), 15)
        draw.ellipse([cx-r, cy-r, cx+r, cy+r], fill=color)
    return img.filter(ImageFilter.GaussianBlur(radius=0.3))


GENERATORS = {
    "Eczema": gen_eczema,
    "Psoriasis": gen_psoriasis,
    "Fungal_Infection": gen_fungal,
    "Contact_Dermatitis": gen_contact_dermatitis,
    "Acne": gen_acne,
}

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    total = 0
    for cls in CLASSES:
        cls_dir = os.path.join(OUT_DIR, cls)
        os.makedirs(cls_dir, exist_ok=True)
        gen_fn = GENERATORS[cls]
        for i in range(IMAGES_PER_CLASS):
            img = gen_fn(IMG_SIZE)
            img.save(os.path.join(cls_dir, f"{cls}_{i:03d}.png"))
            total += 1
        print(f"{cls}: {IMAGES_PER_CLASS} images saved -> {cls_dir}")
    print(f"\nTotal images generated: {total}")
