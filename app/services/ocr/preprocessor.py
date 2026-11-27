from typing import List, Tuple, Optional
import os
import cv2
import numpy as np
from PIL import Image
import io


class ImagePreprocessor:
    """
    OpenCV-based image preprocessor to improve OCR recognition accuracy:
    - Auto-deskewing
    - Grayscale & Adaptive Thresholding
    - Noise filtering / Bilateral Denoising
    - Illumination normalization
    """

    @staticmethod
    def load_image(image_input: str | bytes | np.ndarray) -> np.ndarray:
        if isinstance(image_input, str):
            image = cv2.imread(image_input)
            if image is None:
                raise ValueError(f"Could not load image from path: {image_input}")
            return image
        elif isinstance(image_input, bytes):
            nparr = np.frombuffer(image_input, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Could not decode image from bytes.")
            return image
        elif isinstance(image_input, np.ndarray):
            return image_input
        else:
            raise TypeError("Unsupported image format.")

    @staticmethod
    def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            return image
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def remove_noise(gray_image: np.ndarray) -> np.ndarray:
        # Bilateral filter preserves edges while smoothing flat areas
        return cv2.bilateralFilter(gray_image, d=9, sigmaColor=75, sigmaSpace=75)

    @classmethod
    def deskew(cls, gray_image: np.ndarray) -> np.ndarray:
        """
        Calculates skew angle of text lines and rotates the image back.
        """
        # Invert colors so text is foreground
        thresh = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

        # Find all white pixels (text)
        coords = np.column_stack(np.where(thresh > 0))
        if coords.shape[0] < 50:
            return gray_image  # Not enough pixels to determine skew

        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        elif angle > 45:
            angle = 90 - angle
        else:
            angle = -angle

        # If angle is negligible, do not rotate
        if abs(angle) < 0.5:
            return gray_image

        (h, w) = gray_image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            gray_image,
            M,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )
        return rotated

    @staticmethod
    def adaptive_threshold(gray_image: np.ndarray) -> np.ndarray:
        """
        Applies Otsu's binarization after Gaussian blur.
        """
        blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    @classmethod
    def preprocess_pipeline(cls, image_input: str | bytes | np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Full preprocessing pipeline.
        Returns:
            (original_color_or_gray, clean_binary_image)
        """
        image = cls.load_image(image_input)
        gray = cls.convert_to_grayscale(image)
        denoised = cls.remove_noise(gray)
        deskewed = cls.deskew(denoised)
        binarized = cls.adaptive_threshold(deskewed)
        return image, binarized


def pdf_to_images(pdf_path: str, max_pages: int = 10) -> List[np.ndarray]:
    """
    Converts multi-page PDF into a list of OpenCV BGR images.
    Falls back gracefully if poppler is not installed.
    """
    images = []
    try:
        from pdf2image import convert_from_path
        pil_images = convert_from_path(pdf_path, first_page=1, last_page=max_pages)
        for pil_img in pil_images:
            cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            images.append(cv_img)
        return images
    except Exception:
        # Fallback using pypdf if pdf2image/poppler is unavailable
        try:
            import pypdf
            reader = pypdf.PdfReader(pdf_path)
            for i, page in enumerate(reader.pages[:max_pages]):
                for img in page.images:
                    pil_img = Image.open(io.BytesIO(img.data)).convert("RGB")
                    cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                    images.append(cv_img)
            if images:
                return images
        except Exception:
            pass

    # If conversion failed, raise explicit guidance
    if not images:
        raise RuntimeError(
            "Could not extract images from PDF. Please ensure 'pdf2image' and 'poppler' are installed."
        )
    return images
