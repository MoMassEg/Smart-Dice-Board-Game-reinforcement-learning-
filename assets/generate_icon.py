"""
Icon Generator for Smart Dice Board Game.
Creates a professional multi-resolution Windows .ico file and .png icon.
"""

from PIL import Image, ImageDraw, ImageFont
import os


def create_dice_game_icon(output_ico: str = "assets/dice_icon.ico", output_png: str = "assets/dice_icon.png"):
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # 1. Background circular badge with subtle gradient
    cx, cy = size // 2, size // 2
    r = 120
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(24, 32, 54, 255), outline=(70, 130, 240, 255), width=6)
    
    # 2. Draw 3D-styled isometric dice body
    # Top face (light navy/cyan)
    p_top = [(128, 45), (200, 85), (128, 125), (56, 85)]
    draw.polygon(p_top, fill=(58, 120, 230, 255), outline=(255, 255, 255, 200))

    # Left face (medium blue)
    p_left = [(56, 85), (128, 125), (128, 210), (56, 170)]
    draw.polygon(p_left, fill=(35, 80, 185, 255), outline=(255, 255, 255, 200))

    # Right face (darker blue)
    p_right = [(128, 125), (200, 85), (200, 170), (128, 210)]
    draw.polygon(p_right, fill=(20, 55, 140, 255), outline=(255, 255, 255, 200))

    # 3. Dice Pips (White circles)
    # Center pip on top face
    draw.ellipse([122, 80, 134, 90], fill=(255, 255, 255, 255))
    draw.ellipse([88, 70, 98, 78], fill=(255, 255, 255, 255))
    draw.ellipse([158, 92, 168, 100], fill=(255, 255, 255, 255))

    # Pips on left face
    draw.ellipse([80, 120, 92, 132], fill=(255, 255, 255, 255))
    draw.ellipse([100, 165, 112, 177], fill=(255, 255, 255, 255))

    # Pips on right face
    draw.ellipse([160, 120, 172, 132], fill=(255, 255, 255, 255))
    draw.ellipse([140, 165, 152, 177], fill=(255, 255, 255, 255))

    # 4. Golden Ladder Accent (crossing left to right)
    # Left rail
    draw.line([(40, 190), (95, 60)], fill=(245, 190, 40, 255), width=5)
    # Right rail
    draw.line([(55, 195), (110, 65)], fill=(245, 190, 40, 255), width=5)
    # Rungs
    for t in [0.2, 0.4, 0.6, 0.8]:
        lx = 40 + t * (95 - 40)
        ly = 190 + t * (60 - 190)
        rx = 55 + t * (110 - 55)
        ry = 195 + t * (65 - 195)
        draw.line([(lx, ly), (rx, ry)], fill=(255, 220, 90, 255), width=3)

    # 5. Emerald Snake Accent (winding curve on right)
    snake_points = [(180, 50), (215, 80), (195, 120), (225, 160), (185, 205)]
    draw.line(snake_points, fill=(46, 204, 113, 255), width=6, joint="curve")
    # Snake head
    draw.ellipse([172, 42, 188, 58], fill=(39, 174, 96, 255))
    # Snake eye
    draw.ellipse([176, 46, 180, 50], fill=(241, 196, 15, 255))

    os.makedirs(os.path.dirname(output_ico), exist_ok=True)
    
    # Save High-Res PNG
    img.save(output_png, format="PNG")
    
    # Save multi-size ICO
    icon_sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    img.save(output_ico, format="ICO", sizes=icon_sizes)
    print(f"Created icons:\n  PNG: {output_png}\n  ICO: {output_ico}")


if __name__ == "__main__":
    create_dice_game_icon()
