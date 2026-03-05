import torch
from torchvision import transforms
import numpy as np
import cv2
import tempfile
from fpdf import FPDF
from skimage.morphology import skeletonize
from skimage import img_as_bool
from model import UNet

def load_model():
    model = UNet(n_channels=3, n_classes=1)
    # Check if a trained weights file exists
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.load_state_dict(torch.load('unet_blood_vessel.pth', map_location=device))
        model.to(device)
        model.eval()
        return model, device
    except FileNotFoundError:
        import warnings
        warnings.warn("Pre-trained model weights not found. Returning a randomly initialized model.")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        model.eval()
        return model, device

def process_image(image):
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)

def predict(image, model, device):
    input_tensor = process_image(image).to(device)
    with torch.no_grad():
        output = model(input_tensor)
        pred_mask = (output > 0.5).float()
    pred_mask = pred_mask.squeeze().cpu().numpy()
    return pred_mask


def create_overlay(original_image, mask):
    orig_np = np.array(original_image.resize((512, 512)))
    orig_rgb = cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR)
    color_mask = np.zeros_like(orig_rgb)
    color_mask[:, :, 1] = mask * 255
    overlay = cv2.addWeighted(orig_rgb, 1.0, color_mask, 0.5, 0)
    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    return overlay_rgb

def create_av_overlay(original_image, mask):
    orig_np = np.array(original_image.resize((512, 512)))
    vessel_pixels = orig_np.copy()
    vessel_pixels[mask == 0] = [0, 0, 0]
    r_channel = vessel_pixels[:, :, 0].astype(float)
    g_channel = vessel_pixels[:, :, 1].astype(float)
    b_channel = vessel_pixels[:, :, 2].astype(float)
    intensity = r_channel + g_channel + b_channel + 1e-5
    redness = r_channel / intensity
    av_mask = np.zeros((512, 512, 3), dtype=np.uint8)
    artery_indices = (mask == 1) & (redness > 0.40)
    vein_indices = (mask == 1) & (redness <= 0.40)
    av_mask[artery_indices] = [180, 0, 0]
    av_mask[vein_indices] = [0, 0, 180]
    orig_bgr = cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR)
    av_bgr = cv2.cvtColor(av_mask, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(orig_bgr, 0.8, av_bgr, 0.8, 0)
    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

def detect_anomalies(original_image, mask):
    orig_np = np.array(original_image.resize((512, 512)))
    orig_gray = cv2.cvtColor(orig_np, cv2.COLOR_RGB2GRAY)
    search_area = orig_gray.copy()
    search_area[mask == 1] = 0
    _, exudate_thresh = cv2.threshold(search_area, 180, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(exudate_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    anomaly_img = orig_np.copy()
    anomaly_count = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 5 < area < 200:
            (x, y), radius = cv2.minEnclosingCircle(cnt)
            center = (int(x), int(y))
            radius = int(radius)
            cv2.circle(anomaly_img, center, radius + 5, (255, 255, 0), 2)
            anomaly_count += 1
    return anomaly_img, anomaly_count

def locate_optic_disc(original_image):
    orig_np = np.array(original_image.resize((512, 512)))
    _, g_channel, _ = cv2.split(orig_np)
    blurred = cv2.GaussianBlur(g_channel, (45, 45), 0)
    (minVal, maxVal, minLoc, maxLoc) = cv2.minMaxLoc(blurred)
    od_img = orig_np.copy()
    cv2.circle(od_img, maxLoc, 40, (0, 255, 255), 3)
    cv2.drawMarker(od_img, maxLoc, (0, 255, 255), cv2.MARKER_CROSS, 20, 2)
    return od_img, maxLoc

def fractal_dimension(Z):
    assert(len(Z.shape) == 2)
    def boxcount(Z, k):
        S = np.add.reduceat(
            np.add.resolve_extrapolate(Z, 0), np.arange(0, Z.shape[0], k), axis=0, extrapolate=None) \
          if hasattr(np.add, 'resolve_extrapolate') else \
            np.add.reduceat(Z, np.arange(0, Z.shape[0], k), axis=0)
        S = np.add.reduceat(S, np.arange(0, Z.shape[1], k), axis=1)
        return len(np.where((S > 0) & (S < k*k))[0])
    Z = (Z > 0)
    p = min(Z.shape)
    n = 2**np.floor(np.log(p)/np.log(2))
    n = int(np.log(n)/np.log(2))
    sizes = 2**np.arange(n, 1, -1)
    counts = []
    for size in sizes:
        counts.append(boxcount(Z, size))
    if len(counts) > 0 and len(sizes) > 0:
        coeffs = np.polyfit(np.log(sizes), np.log(counts), 1)
        return -coeffs[0]
    return 0.0

def calculate_tortuosity(skeleton):
    kernel = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]])
    filtered = cv2.filter2D((skeleton*1).astype(np.uint8), -1, kernel)
    endpoints_count = np.sum(filtered == 11)
    arc_length = np.sum(skeleton)
    if endpoints_count > 0:
        estimated_branches = endpoints_count / 2
        tortuosity_index = arc_length / (estimated_branches * 10)
        return tortuosity_index
    return 1.0

def calculate_morphology(mask):
    total_pixels = mask.shape[0] * mask.shape[1]
    vessel_pixels = np.sum(mask == 1)
    density = (vessel_pixels / total_pixels) * 100
    bool_mask = img_as_bool(mask)
    skeleton = skeletonize(bool_mask)
    centerline_pixels = np.sum(skeleton)
    if centerline_pixels > 0:
        avg_thickness = vessel_pixels / centerline_pixels
    else:
        avg_thickness = 0.0
    fractal_dim = fractal_dimension(skeleton)
    tortuosity = calculate_tortuosity(skeleton)
    return density, avg_thickness, skeleton, fractal_dim, tortuosity

def generate_pdf_report(patient_name, patient_age, patient_id, orig_img_path, mask_img_path, overlay_img_path, density, thickness, fractal_dim, tortuosity):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(190, 10, 'Retinal Vessel Segmentation Report', 0, 1, 'C')
    pdf.ln(10)
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(190, 10, 'Patient Information', 0, 1, 'L')
    pdf.set_font('Arial', '', 12)
    pdf.cell(190, 8, f'Name: {patient_name}', 0, 1, 'L')
    pdf.cell(190, 8, f'Age: {patient_age}', 0, 1, 'L')
    pdf.cell(190, 8, f'ID: {patient_id}', 0, 1, 'L')
    pdf.ln(5)
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(190, 10, 'Diagnostic Metrics', 0, 1, 'L')
    pdf.set_font('Arial', '', 12)
    pdf.cell(190, 8, f'Vessel Density: {density:.2f}%', 0, 1, 'L')
    pdf.cell(190, 8, f'Average Vessel Thickness: {thickness:.2f} px', 0, 1, 'L')
    pdf.cell(190, 8, f'Fractal Dimension (Complexity): {fractal_dim:.3f}', 0, 1, 'L')
    pdf.cell(190, 8, f'Tortuosity Index: {tortuosity:.3f}', 0, 1, 'L')
    pdf.ln(10)
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(190, 10, 'Imaging Results (Orig / Mask / Overlay)', 0, 1, 'L')
    y_start = pdf.get_y()
    pdf.image(orig_img_path, x=10, y=y_start, w=55)
    pdf.image(mask_img_path, x=75, y=y_start, w=55)
    pdf.image(overlay_img_path, x=140, y=y_start, w=55)
    pdf.ln(65)
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(190, 10, 'Clinical Recommendation', 0, 1, 'L')
    pdf.set_font('Arial', '', 12)
    if density < 5.0:
         pdf.multi_cell(190, 10, 'WARNING: Low Vascular Density. Immediate clinical review is advised.')
    else:
         pdf.multi_cell(190, 10, 'NORMAL: Metrics within expected ranges for standard review.')
    tmp_pdf = tempfile.NamedTemporaryFile(delete=False, suffix='.pdf')
    pdf.output(tmp_pdf.name)
    return tmp_pdf.name
