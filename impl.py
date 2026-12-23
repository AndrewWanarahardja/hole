
import numpy as np
from PIL import Image
import pygame 

def render_lensing(
    background,
    black_hole_position,
    einstein_radius,
    shadow_radius
):
    # Convert image into a NumPy array
    image = np.array(background).astype(np.float32)

    height, width, channels = image.shape

    # Black hole position
    cx, cy = black_hole_position

    # Generate coordinates for every output pixel
    y, x = np.mgrid[0:height, 0:width]

    # Displacement from the black hole
    dx = x - cx
    dy = y - cy

    # Squared distance from the black hole
    r2 = dx**2 + dy**2

    # Calculate the source coordinates using the lens equation
    strength = einstein_radius**2

    source_x = x - strength * dx / (r2 + 1e-8)
    source_y = y - strength * dy / (r2 + 1e-8)

    # Keep sampling coordinates inside the background image
    source_x = np.mod(source_x,width)
    source_y = np.mod(source_y, height)

    x0 = np.floor(source_x).astype(int)
    y0 = np.floor(source_y).astype(int)

    x1 = (x0 + 1) % width
    y1 = (y0 + 1) % height

    wx = (source_x - x0)[..., np.newaxis]
    wy = (source_y - y0)[..., np.newaxis]

    top = image[y0, x0] * (1 - wx) + image[y0, x1] * wx
    bottom = image[y1, x0] * (1 - wx) + image[y1, x1] * wx

    result = top * (1 - wy) + bottom * wy

    # Apply the black hole shadow
    shadow = r2 < shadow_radius**2
    result[shadow] = 0
    # ring = abs(r2 - einstein_radius**2) < 400
    # result[ring] = 255

    return Image.fromarray(
        np.clip(result, 0, 255).astype(np.uint8)
    )

def calculate_radii(mass_solar, distance_ly, image_width, fov_degrees):
    G = 6.67430e-11
    c = 299792458
    ly = 9.461e15

    solar_mass = 1.98847e30

    # Convert mass to kilograms, light years to meters
    distance = ly * distance_ly
    mass = mass_solar * solar_mass

    # Calculate camera focal length in pixels
    fov = np.radians(fov_degrees)
    focal_length = image_width / (2 * np.tan(fov / 2))

    # Calculate angular radii
    einstein_angle = np.sqrt(
        (4 * G * mass) / (c**2 * distance)
    )

    shadow_angle = (
        3 * np.sqrt(3) * G * mass
    ) / (c**2 * distance)

    # Convert angular radii to pixels
    einstein_radius = focal_length * einstein_angle
    shadow_radius = focal_length * shadow_angle

    return einstein_radius, shadow_radius

def convert_to_surface(image):
    return pygame.image.frombytes(
        image.tobytes(),
        image.size,
        image.mode
    )

# ----------------------------------
# Main program
# ----------------------------------

def draw_slider(screen, x, y, slider_width, label, value, min_value, max_value):
    font = pygame.font.SysFont(None, 24)

    # Slider label
    text = font.render(f"{label}: {value:.2e}", True, (255, 255, 255))
    screen.blit(text, (x, y - 30))

    # Slider track
    pygame.draw.line(
        screen, (150, 150, 150),
        (x, y), (x + slider_width, y), 4
    )

    # Convert value to slider position using logarithmic scaling
    ratio = (
        np.log10(value) - np.log10(min_value)
    ) / (
        np.log10(max_value) - np.log10(min_value)
    )

    handle_x = x + ratio * slider_width

    pygame.draw.circle(
        screen, (100, 180, 255),
        (int(handle_x), y), 9
    )
    
def slider_value(mouse_x, x, slider_width, min_value, max_value):
    ratio = (mouse_x - x) / slider_width
    ratio = np.clip(ratio, 0, 1)

    log_value = (
        np.log10(min_value)
        + ratio * (np.log10(max_value) - np.log10(min_value))
    )

    return 10 ** log_value

def draw_button(screen, rect, text):
    pygame.draw.rect(screen, (65, 75, 95), rect)
    pygame.draw.rect(screen, (180, 190, 210), rect, 2)

    font = pygame.font.SysFont(None, 24)
    label = font.render(text, True, (255, 255, 255))

    screen.blit(
        label,
        label.get_rect(center=rect.center)
    )

def main():
    backgrounds = ["starfield_loop_2.jpg", "porygon.jpg"]
    bg_images = []
    for image_path in backgrounds:
        image = Image.open(image_path).convert("RGB")
        bg_images.append(image)

    background_index = 0
    background = bg_images[background_index]
    width, height = background.size


    # Initialize pygame
    pygame.init()

    # Create window
    panel_width = 250
    screen = pygame.display.set_mode((width + panel_width, height))
    pygame.display.set_caption("Black Hole Gravitational Lensing")

    # Slider values
    mass_solar = 1e11
    min_mass = 1e6
    max_mass = 1e12

    distance = 1e1
    min_distance = 1e-1
    max_distance = 1e4

    active_slider = None

    # Initial black hole position
    black_hole_position = (width // 2, height // 2)

    # Initial rendering
    einstein_radius, shadow_radius = calculate_radii(
        mass_solar=1e11,
        distance_ly=1e1,
        image_width=width,
        fov_degrees=60
    )

    result = render_lensing(
        background,
        black_hole_position,
        einstein_radius,
        shadow_radius
    )

    surface = convert_to_surface(result)



    # Main loop
    running = True
    dragging = False
    needs_update = False
    clock = pygame.time.Clock()

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    mx, my = event.pos

                    if 85 <= my <= 115 and width + 30 <= mx <= width + 210:
                        active_slider = "mass"

                    elif 185 <= my <= 215 and width + 30 <= mx <= width + 210:
                        active_slider = "distance"

                    else:
                        dragging = True

                    if next_rect.collidepoint(mx, my):
                        background_index = (
                            background_index + 1
                        ) % len(backgrounds)

                        background = bg_images[background_index]
                        needs_update = True

            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    dragging = False
                    active_slider = None

            elif event.type == pygame.MOUSEMOTION:
                mx, my = event.pos

                if active_slider == "mass":
                    mass_solar = slider_value(
                        mx, width + 30, 180, min_mass, max_mass
                    )
                    needs_update = True

                elif active_slider == "distance":
                    distance = slider_value(
                        mx, width + 30, 180, min_distance, max_distance
                    )
                    needs_update = True

                elif dragging and mx < width and my < height:
                    black_hole_position = event.pos
                    needs_update = True

        if needs_update == True:
            einstein_radius, shadow_radius = calculate_radii(mass_solar, distance, width, 60)
            result = render_lensing(background, black_hole_position, einstein_radius, shadow_radius)
            surface = convert_to_surface(result)
            needs_update = False

        screen.blit(surface, (0, 0))
        screen.fill((20, 20, 30), (width, 0, panel_width, height))

        draw_slider(
            screen, width + 30, 100, 180,
            "Mass (kg)", mass_solar, min_mass, max_mass
        )

        draw_slider(
            screen, width + 30, 200, 180,
            "Distance (ly)", distance, min_distance, max_distance
        )

        next_rect = pygame.Rect(width + 30, 300, 85, 35)
        draw_button(screen, next_rect, "Next")

        pygame.display.flip()
        clock.tick(60)
    pygame.quit()

if __name__ == "__main__":
    main()
