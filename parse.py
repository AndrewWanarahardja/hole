import argparse
from impl import render_lensing, calculate_radii
from PIL import Image
import sys

"""
Commands to try :
python parse.py --bg starfield_loop_2.jpg --out blackhole.jpg
python parse.py --bg starfield_loop_2.jpg --pos 590 60 --out einstein_ring.png
python parse.py --bg starfield_loop_2.jpg --mass 5e11 --distance 5 --out heavier_closer.png
"""
def valid_mass(mass):
    mass = float(mass)
    if mass < 1e6 or mass > 1e12:
        raise argparse.ArgumentTypeError("mass must be between 1e6 and 1e12 kg")
    return mass

def valid_distance(dist):
    dist = float(dist)
    if dist < 1e-1 or dist > 1e4:
        raise argparse.ArgumentTypeError("distance must be between 1e-1 and 1e4 light years")
    return dist

def parse_arguments():
    parser = argparse.ArgumentParser(description="Black Hole Gravitational Lensing Renderer")

    parser.add_argument("--bg", type=str, default="starfield_loop_2.png")

    parser.add_argument("--mass", type=valid_mass, default=1e11, help="black hole mass in solar masses")
    parser.add_argument("--distance", type=valid_distance, default=1e1, help="distance to black hole in light years")
    parser.add_argument("--pos", type=int, nargs=2, default=None, help="(x, y) position of black hole on screen")

    parser.add_argument("--out", type=str, default="output.png")

    return parser.parse_args()

def main():
    args = parse_arguments()

    background = Image.open(args.bg).convert("RGB")
    width, height = background.size

    if args.pos is None:
        x, y = width // 2, height // 2
    else:
        x, y = args.pos[0], args.pos[1] 

    try:
        if x < 0 or y < 0 or x > width or y > height:
            raise ValueError("positions must be inside the picture, this picture is " + str(width) + "x" + str(height) + " (width x height)")
    except ValueError as e:
        print(f"parse.py: error: argument --pos: {e}")
        sys.exit(1)

    einstein_radius, shadow_radius = calculate_radii(args.mass, args.distance, width, 60)
    result = render_lensing(background, (x, y), einstein_radius, shadow_radius)
    result.save(args.out)

    print(f"Image saved to {args.out}")

if __name__ == "__main__":
    main()