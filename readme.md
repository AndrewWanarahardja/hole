Hello there!
This was made by Andrew, Davin, and Farrel for the purposes of an assignment

This code is made to simulate the distortions caused by a black hole of a certain mass and distance from us, the observer. The scene behind is assumed to be infinitely far away. While it is meant to simulate a black hole, it doesn't use relativity, and only counts with the point mass lensing equation. The scenes behind has dimensions that was cropped manually

It works by asking each pixel, where should the pixel get it's color from? we could do this with the help of the point mass lensing equation, which returns the actual angle where the object seen actually comes from. given that direction, it samples from a pixel in the background picture. To handle those that come from outside the picture, it was made to wrap around, so it's as if there are the same copies of the image above, below, and to the sides of the visible picture.

There are two things to do here:
1. Run the interactive
2. Run the renderer

Before running the code:
1. Make a virtual environment by running python -m venv .venv
2. Activate the virtual environment by running env\scripts\activate
3. Download the requirements by running pip install -r requirements.txt


# Running the interactive:
to run the interactive, type "python impl.py" in the CLI. There are several things that you can do. 
1. You could adjust the mass and the distance of the black hole. This can be done by adjusting the slider to the right. 
2. You could change the scene. By default, there are two: starfield_loop_2.jpg and porygon.jpg. This can be done by clicking the next button. You could also add another scene by putting the image in the root folder and adding it to the backgrounds list in line 156 of impl.py. However, do make sure that the dimensions are 740x413 as the current implementation does not have the function to adjust the size of the image.
3. You could change the location of the black hole by clicking and dragging the black hole.

# Running the renderer
This is a renderer meant to make images that will be reproducible.
an valid example to run this would be "python render.py --bg starfield_loop_2.jpg". This would create an image with all the parameters at default value, showing a black hole. There are several arguments that can be adjusted.
1. --bg. the parameter for the background image used. Mandatory.
2. --mass. Needs 1 value after it, representing the mass of the black hole, in terms of solar masses. Only accepts numbers from 1e6 to 1e12
3. --distance. Needs 1 value after it, representing the distnace of the black hole, in terms of light years. Only accepts values from 1e-1 to 1e4
4. --pos. Needs 2 values after it. representing the position of the blackhole on screen. in (x, y) format in pixels
5. --out. the output filename.




