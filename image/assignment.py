from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def apply_band_filter(img, D0, W, filter_type):
    """تطبيق Band-Reject أو Band-Pass على صورة grayscale."""

    # تحويل فورييه ونقل الترددات إلى مركز الصورة
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)

    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2

    # حساب المسافة من مركز الترددات لكل نقطة
    y, x = np.ogrid[:rows, :cols]
    distance = np.sqrt((y - crow) ** 2 + (x - ccol) ** 2)

    # تحديد نطاق الترددات
    in_band = (
        (distance >= D0 - W / 2) &
        (distance <= D0 + W / 2)
    )

    if filter_type == "reject":
        # يحذف النطاق المحدد ويُبقي باقي الترددات
        mask = (~in_band).astype(np.float32)
    elif filter_type == "pass":
        # يُبقي النطاق المحدد ويحذف باقي الترددات
        mask = in_band.astype(np.float32)
    else:
        raise ValueError('filter_type يجب أن يكون "reject" أو "pass".')

    # تطبيق القناع والتحويل العكسي
    filtered = fshift * mask
    f_ishift = np.fft.ifftshift(filtered)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)

    return img_back, mask, fshift


def band_reject(img, D0=30, W=15):
    """دالة Band-Reject."""
    return apply_band_filter(img, D0, W, "reject")


def band_pass(img, D0=30, W=15):
    """دالة Band-Pass."""
    return apply_band_filter(img, D0, W, "pass")


# قراءة الصورة باللون الرمادي (بجانب ملف السكربت نفسه)
IMAGE_NAME = "Screenshot (19).png"
image_path = Path(__file__).resolve().with_name(IMAGE_NAME)

if not image_path.is_file():
    raise FileNotFoundError(f"Image not found: {image_path}")

with Image.open(image_path) as pil_image:
    img = np.array(pil_image.convert("L"), dtype=np.uint8)

# تطبيق الدالتين
reject_result, reject_mask, fshift = band_reject(img, D0=30, W=15)
pass_result, pass_mask, _ = band_pass(img, D0=30, W=15)

# عرض النتائج
plt.figure(figsize=(15, 9))

plt.subplot(2, 3, 1)
plt.imshow(img, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 3, 2)
fourier_spectrum = np.log1p(np.abs(fshift))
# ضبط التباين حتى تظهر تفاصيل الطيف بدلًا من صورة رمادية شبه موحدة
plt.imshow(
    fourier_spectrum,
    cmap="gray",
    vmin=np.percentile(fourier_spectrum, 5),
    vmax=np.percentile(fourier_spectrum, 99),
)
plt.title("Fourier Transform")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(reject_mask, cmap="gray")
plt.title("Band-Reject Mask")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(reject_result, cmap="gray")
plt.title("Band-Reject Result")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(pass_mask, cmap="gray")
plt.title("Band-Pass Mask")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(pass_result, cmap="gray")
plt.title("Band-Pass Result")
plt.axis("off")

plt.tight_layout()

# حفظ النتيجة كصورة حتى يكون الناتج متاحًا دائمًا
output_path = image_path.with_name("assignment_result.png")
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"Saved result to: {output_path}")

plt.show()