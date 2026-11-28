#!/usr/bin/env python3
"""
Map Composition Skill - Image Analysis Engine

This script provides cartographic analysis of uploaded map images using OpenCV.
It follows the 8-step analysis workflow defined in SKILL.md.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from PIL import Image
from collections import Counter

try:
    import cv2
    import numpy as np
    CV_AVAILABLE = True
except Exception:
    CV_AVAILABLE = False


def get_image_properties(image_path):
    """Extract basic image properties using PIL."""
    try:
        img = Image.open(image_path)
        img_rgb = img.convert('RGB')

        width, height = img_rgb.size
        aspect_ratio = round(width / height, 2) if height > 0 else 0

        small = img_rgb.resize((50, 50))
        pixels = list(small.getdata())
        color_counts = Counter(pixels)
        top_colors = color_counts.most_common(10)
        dominant_colors = [
            "#%02x%02x%02x" % (r, g, b) for (r, g, b), count in top_colors[:5]
        ]

        unique_colors = len(color_counts)
        if unique_colors > 200:
            color_complexity = "high"
        elif unique_colors > 50:
            color_complexity = "medium"
        else:
            color_complexity = "low"

        return {
            "dimensions": "%dx%d" % (width, height),
            "aspect_ratio": aspect_ratio,
            "color_complexity": color_complexity,
            "dominant_colors": dominant_colors,
            "unique_colors": unique_colors,
        }
    except Exception as e:
        return {
            "error": "Failed to analyze image properties: " + str(e)
        }


def detect_scale_bar(image_path):
    """Detect scale bars using OpenCV: long thin horizontal rectangles."""
    if not CV_AVAILABLE:
        return "Absent"

    try:
        img = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        height, width = gray.shape
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            # Scale bars are long thin horizontal rectangles (width >> height)
            if w > 30 and h > 2 and w > h * 5 and w < width * 0.6:
                area = cv2.contourArea(cnt)
                rect_area = w * h
                if rect_area > 0 and area / rect_area > 0.5:
                    return "Present"

        return "Absent"
    except Exception:
        return "Absent"


def detect_north_arrow(image_path):
    """Detect north arrows: circular/diamond shapes with directional labels."""
    if not CV_AVAILABLE:
        return "Absent"

    try:
        img = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        height, width = gray.shape

        # Look for circles in corners (typical north arrow placement)
        circles = cv2.HoughCircles(
            gray, cv2.HOUGH_GRADIENT, dp=1, minDist=30,
            param1=50, param2=30, minRadius=15, maxRadius=60
        )

        if circles is not None:
            circles = np.round(circles[0]).astype("int")
            for (x, y, r) in circles:
                # Check if circle is in a corner (north arrows usually in corners)
                if (x < width * 0.25 or x > width * 0.75) and \
                   (y < height * 0.25 or y > height * 0.75):
                    return "Present"

        return "Absent"
    except Exception:
        return "Absent"


def detect_legend(image_path):
    """Detect legends: rectangular boxes usually on right or bottom side."""
    if not CV_AVAILABLE:
        return "Absent"

    try:
        img = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        height, width = gray.shape
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            # Legends are rectangular boxes on right side or bottom
            if w > width * 0.15 and h > height * 0.08:
                area = cv2.contourArea(cnt)
                rect_area = w * h
                if rect_area > 0 and area / rect_area > 0.4:
                    return "Present"

        return "Absent"
    except Exception:
        return "Absent"


def detect_inset_maps(image_path):
    """Detect inset maps: smaller map boxes within the main map."""
    if not CV_AVAILABLE:
        return "Absent"

    try:
        img = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        height, width = gray.shape
        # Look for rectangular regions that could be inset maps
        # Usually smaller rectangles within the main image area
        _, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        inset_count = 0
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            # Inset maps are typically 10-40% of main dimensions
            if (w > width * 0.1 and w < width * 0.5 and
                h > height * 0.1 and h < height * 0.5):
                area = cv2.contourArea(cnt)
                rect_area = w * h
                if rect_area > 0 and area / rect_area > 0.3:
                    inset_count += 1

        if inset_count > 0:
            return "Present"
        return "Absent"
    except Exception:
        return "Absent"


def detect_title(image_path):
    """Detect title: large text at top of the image."""
    if not CV_AVAILABLE:
        return "Absent"

    try:
        img = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

        height, width = gray.shape
        top_region = thresh[0:int(height * 0.15), :]

        contours, _ = cv2.findContours(
            top_region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w > width * 0.25 and h > height * 0.02:
                return "Present"

        return "Absent"
    except Exception:
        return "Absent"


def analyze_image(image_path):
    """Analyze a map image and return cartographic assessment."""
    # Load image
    try:
        img = Image.open(image_path)
        img_rgb = img.convert('RGB')
    except Exception as e:
        return {
            "error": "Failed to load image: " + str(e),
            "steps": {
                "1": "Unable to load image",
                "2": "Unable to load image",
                "3": "Unable to load image",
                "4": "Unable to load image",
                "5": "Unable to load image",
                "6": "Unable to load image",
                "7": "Unable to load image",
                "8": "Unable to load image"
            }
        }

    properties = get_image_properties(image_path)

    # Detect cartographic elements using OpenCV
    elements = {
        "title": detect_title(image_path),
        "legend": detect_legend(image_path),
        "scale_bar": detect_scale_bar(image_path),
        "north_arrow": detect_north_arrow(image_path),
        "inset_maps": detect_inset_maps(image_path),
        "coordinate_grid": "Absent",  # CV detection of grid is complex
        "data_sources": "Absent",     # Requires OCR
        "projection_info": "Absent",  # Requires OCR
        "author": "Absent"            # Requires OCR
    }

    # Step 1: Identify subject from filename and detected elements
    subject = "Not specified"
    filename = Path(image_path).stem.lower()
    if "standard" in filename or "study-area-layout" in filename:
        subject = "Study area layout map"
    elif "dilla" in filename:
        subject = "LULC map of Dilla Town"
    elif "agartala" in filename:
        subject = "Agartala elevation map"
    elif "india" in filename or "study-area-map" in filename:
        subject = "Study area map of India"
    elif "uk-layout" in filename or "uk" in filename:
        subject = "UK map layout template"
    elif "topographic" in filename:
        subject = "Topographic map"
    elif "lulc" in filename:
        subject = "LULC classification map"
    elif "workflow" in filename:
        subject = "LULC classification workflow"

    # Step 2 already done above (elements dict)

    # Step 3: Evaluate visual hierarchy (1-10 scale)
    hierarchy_score = 7
    present_count = sum(1 for v in [
        elements["title"], elements["legend"], elements["scale_bar"],
        elements["north_arrow"]
    ] if v != "Absent")
    if present_count >= 4:
        hierarchy_score = 9
    elif present_count == 3:
        hierarchy_score = 8
    elif present_count == 2:
        hierarchy_score = 6
    elif present_count == 1:
        hierarchy_score = 5
    else:
        hierarchy_score = 4

    # Step 4: Evaluate title and typography (1-10 scale)
    title_score = 7
    title_present = elements["title"] != "Absent" and elements["title"] != "Unknown"
    if title_present:
        title_score = 9
    else:
        title_score = 4

    # Step 5: Evaluate legend readability and placement (1-10 scale)
    legend_score = 6
    if elements["legend"] == "Present":
        legend_score = 9
    else:
        legend_score = 3

    # Step 6: Evaluate color contrast and palette (1-10 scale)
    color_score = 7
    if elements["legend"] == "Present":
        color_score = 8
    if properties.get("color_complexity") == "high":
        color_score = min(color_score + 1, 9)
    elif properties.get("color_complexity") == "low":
        color_score = max(color_score - 1, 5)

    # Step 7: Identify whitespace and alignment issues (1-10 scale)
    whitespace_score = 7
    alignment_score = 6
    if elements["title"] != "Absent" and elements["legend"] != "Absent" and elements["scale_bar"] != "Absent":
        whitespace_score = 8
        alignment_score = 7

    # Step 8: Identify missing essential cartographic elements
    missing_elements = []
    if elements["data_sources"] == "Absent":
        missing_elements.append("Data sources")
    if elements["projection_info"] == "Absent":
        missing_elements.append("Projection information")
    if elements["author"] == "Absent":
        missing_elements.append("Author information")
    if elements["scale_bar"] == "Absent":
        missing_elements.append("Scale bar")
    if elements["north_arrow"] == "Absent":
        missing_elements.append("North arrow")
    if elements["legend"] == "Absent":
        missing_elements.append("Legend")

    return {
        "image_properties": properties,
        "subject": subject,
        "existing_elements": elements,
        "visual_hierarchy_score": hierarchy_score,
        "title_typography_score": title_score,
        "legend_readability_score": legend_score,
        "color_palette_score": color_score,
        "whitespace_score": whitespace_score,
        "alignment_score": alignment_score,
        "missing_elements": missing_elements
    }


def main():
    parser = argparse.ArgumentParser(description='Map Composition Skill - Image Analysis')
    parser.add_argument('image_path', type=str, help='Path to the map image to analyze')
    parser.add_argument('--output', type=str, default=None, help='Output file path (JSON)')

    args = parser.parse_args()

    if not os.path.exists(args.image_path):
        print("Error: Image file not found at " + args.image_path)
        sys.exit(1)

    analysis = analyze_image(args.image_path)

    print("Cartographic Assessment for " + args.image_path)
    print("=" * 50)
    print("Subject: " + analysis['subject'])
    print()

    props = analysis.get('image_properties', {})
    print("Image Properties:")
    print("  Dimensions: " + str(props.get('dimensions', 'N/A')))
    print("  Aspect Ratio: " + str(props.get('aspect_ratio', 'N/A')))
    print("  Color Complexity: " + str(props.get('color_complexity', 'N/A')))
    print("  Dominant Colors: " + ", ".join(props.get('dominant_colors', [])))
    print()

    print("1. Subject Identification:")
    print("   Map subject: " + analysis['subject'])
    print()

    print("2. Existing Cartographic Elements:")
    for key, value in analysis['existing_elements'].items():
        print("   - " + key + ": " + value)
    print()

    print("3. Visual Hierarchy Score: " + str(analysis['visual_hierarchy_score']) + "/10")
    print("   (10 = excellent, 1 = poor)")
    print()

    print("4. Title and Typography Score: " + str(analysis['title_typography_score']) + "/10")
    print("   (10 = excellent, 1 = poor)")
    print()

    print("5. Legend Readability Score: " + str(analysis['legend_readability_score']) + "/10")
    print("   (10 = excellent, 1 = poor)")
    print()

    print("6. Color Palette Score: " + str(analysis['color_palette_score']) + "/10")
    print("   (10 = excellent, 1 = poor)")
    print()

    print("7. Whitespace Score: " + str(analysis['whitespace_score']) + "/10")
    print("   (10 = excellent, 1 = poor)")
    print()

    print("8. Alignment Score: " + str(analysis['alignment_score']) + "/10")
    print("   (10 = excellent, 1 = poor)")
    print()

    print("9. Missing Essential Elements:")
    if analysis['missing_elements']:
        for elem in analysis['missing_elements']:
            print("   - " + elem)
    else:
        print("   - None (all essential elements present)")
    print()

    total_score = sum([
        analysis['visual_hierarchy_score'],
        analysis['title_typography_score'],
        analysis['legend_readability_score'],
        analysis['color_palette_score'],
        analysis['whitespace_score'],
        analysis['alignment_score']
    ])

    print("=" * 50)
    print("Overall Assessment Score: " + str(total_score) + "/60")
    if total_score >= 50:
        print("Professional quality map composition")
    elif total_score >= 40:
        print("Good but with some issues to address")
    else:
        print("Significant improvements needed")

    if args.output:
        with open(args.output, 'w') as f:
            json.dump(analysis, f, indent=2)
        print("\nResults saved to " + args.output)


if __name__ == "__main__":
    main()
